"""
Living ZeroNN Perturbation Sensor — Pre-Registered 3-Family Confirmatory Benchmark (v15, Post-R14 Audit)
(`experiments/living_zeronn_perturbation/exp_living_zeronn_perturbation_sensor.py`).

Remediated against Cold-Start Adversarial Pre-Run Audits R1–R14 (v15):
  - R14-P0-1 (Ambient-Difference Order Factorization + Condition-Aware Projection Uncertainty):
    `_build_order_euclidean_witness` now constructs the training basis from the exact ambient difference
    `D_amb = r1a - r1b` FIRST (`q_0 = D_amb / ||D_amb||`, `q_1` from re-orthogonalized midpoint `M_amb =
    0.5*r1a + 0.5*r1b`, guaranteeing exact bit-zero orthogonal direction error `u0[1] == u1[1] == m_orth`),
    `_score_order_pair` independently verifies `s_ab2`, `s_ba2` against direct ambient arithmetic, AND
    `_canonical_order_metrics_from_witness` uses condition-aware uncertainty deadzones
    `tau_k = max(1e-15, 1e-13 * (n0 + n1) * (||u_k - mid|| + dn) / dn)` so unresolved float64 input/QR
    rounding can NEVER manufacture a favorable classification even under dense orthogonal rotations.
  - R14-P0-2 & R14-P1-2 (Column-Normalized Douglas-Lemma SVD Joint Skew-Contraction Validator):
    `_check_f1_cue_vec_link` enforces exact per-probe skew contraction (`T==0 => Tq==0`, `p_cv <= 0.5*p_lf`),
    exact duplicate preservation, AND the exact AM-GM column-normalized SVD contraction bound
    `||R~_cv V diag(1 / sqrt(0.5*(1+theta)*s_k^2 + (1+1/theta)*eps_qr^2))||_2 <= 1.0` at BOTH
    `theta = 1e-10` (1e-10 multiplicative sharpness) AND `theta = 1e-6` (3e-12 nullspace sharpness,
    closing antipodal & arbitrary linear-combination attacks by 9+ orders of magnitude while mathematically
    guaranteeing zero false rejections on all saturating near-coincident physical skew contractions).
  - R14-P0-3 (Scale-Safe Exact-Zero & Underflow Guard):
    `_validate_order_arm_row` rejects any nonzero witness column whose serialized squared norm `raw_norms_sq[p]`
    or `G4[1,1]` underflowed to float64 `0.0`; static zero-or-unit and full-Z validators check witness
    coordinates and `_safe_norm` directly.
  - R14-P0-4 (Pure Multiplicative 60-Digit Cross-Resolution Cauchy-Schwarz & Sub-Resolution Guard):
    Shared `_canonical_train_contrast_cos(ip_tr, dn01, dn005)` removes all additive `1e-30` slack, enforces
    `|ip_tr| <= dn01 * dn005 * (1 + 1e-12)` in 60-digit Decimal, and conservatively returns `0.0` (reversal)
    whenever `dn01 <= 1e-12` or `dn005 <= 1e-12`.
  - R14-P1-1 (Verified Permutation-Invariant Donor Witness Floor Postcondition):
    `_build_donor_euclidean_witness` uses permutation-invariant `n_xr_lb = n_xr * (1 - 1e-13)` for
    `n_xr < 0.25e-12` and exact difference-of-squares `(tgt2 - n_par)*(tgt2 + n_par)` for `n_xr >= 0.25e-12`,
    with a fail-closed `_check(_safe_norm(col) > 1e-12)` postcondition on every valid prototype & eval.
"""

from __future__ import annotations

import os

for _env_key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_env_key] = "1"

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
from decimal import Decimal, localcontext
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
import resource
import subprocess
import sys
import time
from typing import Any, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import zero_nn.living_perturbation_sensor as sensor_mod
from zero_nn.living_perturbation_sensor import (
    LivingSensorConfig,
    LivingZeroNNPerturbationSensor,
    build_householder_reflection,
    solve_burg_anchors_pure_np,
)

SCRIPT_PATH = Path(__file__).resolve()
SENSOR_MODULE_PATH = ROOT / "zero_nn" / "living_perturbation_sensor.py"
TEST_MODULE_PATH = ROOT / "tests" / "test_living_perturbation_sensor.py"
PREREG_PATH = SCRIPT_PATH.parent / "PREREGISTRATION_LIVING_ZERONN_SENSOR.md"
RECEIPTS_DIR = SCRIPT_PATH.parent / "receipts"

CORE_TRACKED_FILES: dict[str, Path] = {
    "sensor_module": SENSOR_MODULE_PATH,
    "test_module": TEST_MODULE_PATH,
    "preregistration": PREREG_PATH,
    "driver": SCRIPT_PATH,
}

VALIDATION_SEEDS = tuple(range(1000, 1006))
LEGACY_BURG_SEEDS = tuple(range(73100, 73124))
DRY_RUN_F1_SEEDS = (2000, 2001)
DRY_RUN_F2_SEEDS = (2100, 2101)
DRY_RUN_F3_SEEDS = (2200, 2201)
CONF_F1_BLOCK1_SEEDS = tuple(range(74100, 74112))
CONF_F1_BLOCK2_SEEDS = tuple(range(74112, 74124))
CONF_F1_SEEDS = CONF_F1_BLOCK1_SEEDS + CONF_F1_BLOCK2_SEEDS
CONF_F2_SEEDS = tuple(range(74200, 74224))
CONF_F3_SEEDS = tuple(range(74300, 74316))

BASE_PIN = "f0a7a51344"

EXPECTED_F1_ARMS: tuple[str, ...] = (
    "dyn_canonical_knuc0",
    "dyn_gm_ext",
    "dyn_no_meta",
    "dyn_sym_clr_only",
    "frozen_avg_living_K_replay",
    "frozen_dormant_K",
    "frozen_equil_norm_matched_K",
    "frozen_norm_matched_K",
    "frozen_sym_chiral",
    "living_cue_vec",
    "living_flat_matched_ro",
    "living_frontier_ro",
    "living_history_frozen_probe",
    "permuted_chance_null",
    "permuted_shared_order",
    "static_full_Z",
    "static_gram_ZZt",
    "static_pull_q",
    "trans_A_only",
    "trans_KA_only",
    "trans_K_only",
    "trans_matched_null",
    "trans_trace_only",
)
EXPECTED_F2_ARMS: tuple[str, ...] = (
    "donor_reassigned_null",
    "dyn_sym_clr_only",
    "frozen_dormant_K",
    "frozen_norm_matched_K",
    "frozen_sym_chiral",
    "living_flat_matched_ro",
    "living_frontier_ro",
    "permuted_donor_chance_null",
    "static_full_Z",
    "static_gram_ZZt",
    "static_pull_q",
    "trans_A_only",
    "trans_KA_only",
    "trans_K_only",
    "trans_matched_null",
    "trans_trace_only",
)
EXPECTED_F3_ORDER_ARMS: tuple[str, ...] = (
    "dyn_sym_clr_only",
    "frozen_dormant_K",
    "frozen_norm_matched_K",
    "living_flat_matched_ro",
    "living_frontier_ro",
    "permuted_chance_null",
    "permuted_shared_order",
    "static_full_Z",
    "static_gram_ZZt",
    "static_pull_q",
    "trans_A_only",
    "trans_KA_only",
    "trans_K_only",
    "trans_matched_null",
    "trans_trace_only",
)
EXPECTED_F3_DONOR_ARMS: tuple[str, ...] = (
    "dyn_sym_clr_only",
    "frozen_dormant_K",
    "frozen_norm_matched_K",
    "living_flat_matched_ro",
    "living_frontier_ro",
    "permuted_donor_chance_null",
    "static_full_Z",
    "static_gram_ZZt",
    "static_pull_q",
    "trans_A_only",
    "trans_KA_only",
    "trans_K_only",
    "trans_matched_null",
    "trans_trace_only",
)

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "had", "has", "have",
    "in", "into", "is", "it", "its", "of", "on", "or", "that", "the", "their", "them",
    "they", "this", "through", "to", "was", "were", "when", "where", "which", "while",
    "with", "within", "without", "over", "under", "across", "near", "after", "before",
    "during", "between", "around", "along", "toward", "upon", "each", "every", "some",
    "more", "most", "both", "than", "then", "still", "very", "also", "only", "just",
})


def _check(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise RuntimeError(msg)


def _sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _rss_info() -> dict[str, Any]:
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        gb = float(raw) / float(1024 ** 3)
        unit = "bytes_darwin"
    else:
        gb = float(raw) / float(1024 ** 2)
        unit = "kib_linux"
    return {"peak_rss_raw": raw, "peak_rss_unit": unit, "peak_rss_gb": round(gb, 4)}


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros_like(v)


def _unit_rows(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-12)


def _sattolo_derangement(items: Sequence[Any], rng: np.random.Generator) -> list[Any]:
    out = list(items)
    n = len(out)
    for i in range(n - 1, 0, -1):
        j = int(rng.integers(0, i))
        out[i], out[j] = out[j], out[i]
    return out


def _shared_order_permutation_indices(n_target: int, ref_idx: Sequence[int]) -> list[int]:
    """
    Pre-registered deterministic shared-order permutation index mapping (R4-P1-2).
    Given a valid reference permutation `ref_idx` of `range(n_r)` (meaning output position `p`
    receives input item `ref_idx[p]`):
      - When `n_target == n_r`, returns `list(ref_idx)` directly (exact permutation match, NOT inverse!).
      - When `n_target != n_r`, computes the exact reference output rank `inv_ref[orig] = out_pos`
        for every `orig in range(n_r)` and sorts `k in range(n_target)` by the strictly tie-free key
        `(inv_ref[int(k * n_r // n_target)], k)`, guaranteeing a bijective permutation that preserves
        macro-order, identity, and complete token multiset.
    """
    n_r = len(ref_idx)
    _check(n_r >= 1 and n_target >= 1, f"Shared-order permutation requires positive lengths, got ({n_target}, {n_r})")
    ref_list = [int(x) for x in ref_idx]
    _check(sorted(ref_list) == list(range(n_r)), "ref_idx must be a valid permutation of range(n_r)")
    if n_target == n_r:
        return ref_list
    inv_ref = [0] * n_r
    for out_pos, orig_pos in enumerate(ref_list):
        inv_ref[orig_pos] = out_pos
    return sorted(range(n_target), key=lambda k: (inv_ref[int(k * n_r // n_target)], k))


def _is_strict_bool(v: Any) -> bool:
    return type(v) is bool


def _is_strict_int(v: Any) -> bool:
    return type(v) is int


def _is_strict_real(v: Any) -> bool:
    if type(v) is bool or not isinstance(v, (int, float)):
        return False
    try:
        fv = float(v)
    except OverflowError:
        return False
    return math.isfinite(fv)


def _procrustes_aligned_err(Z_cand: np.ndarray, Z_target: np.ndarray) -> float:
    """Exact orthogonal Procrustes discrepancy `min_{R in O(D)} ||Z_cand R - Z_target||_F`."""
    M = Z_cand.T @ Z_target
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt
    return float(np.linalg.norm(Z_cand @ R - Z_target, ord="fro"))


def _nested_close(a: Any, b: Any, *, rel_tol: float = 1e-9, abs_tol: float = 1e-15) -> bool:
    """
    Threshold- and exact-type-preserving structural comparison (R5-P1-1 / R5-P2-1):
      - `bool` matches `bool` identically.
      - Whenever the reference `b` is a strict `int` (counts, totals, indices), `a` MUST be an
        identical strict `int` (rejects `48.000000001` vs `48`).
      - Whenever float reference `b == 0.0`, requires exact `float(a) == 0.0` (preserves exact-zero
        invariants like `max_transplant_z_gap == 0.0` and `max_matched_null_diff_norm == 0.0`).
      - Otherwise uses tight relative+tiny-absolute tolerance `rel_tol * max(|a|, |b|) + abs_tol`
        so threshold violations like `2e-11` vs `1e-14` or `5e-11` vs `0.0` never slip through.
    """
    if type(a) is bool or type(b) is bool:
        return (type(a) is bool) and (type(b) is bool) and (a == b)
    if a is None or b is None:
        return (a is None) and (b is None)
    if type(b) is int:
        return (type(a) is int) and (a == b)
    if isinstance(b, float):
        if not (_is_strict_real(a) and _is_strict_real(b)):
            return False
        fa, fb = float(a), float(b)
        if fb == 0.0:
            return fa == 0.0
        return abs(fa - fb) <= rel_tol * max(abs(fa), abs(fb)) + abs_tol
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_nested_close(a[k], b[k], rel_tol=rel_tol, abs_tol=abs_tol) for k in a.keys())
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(_nested_close(x, y, rel_tol=rel_tol, abs_tol=abs_tol) for x, y in zip(a, b))
    return False


def _strict_exact_equal(a: Any, b: Any) -> bool:
    """Recursive exact-type, exact-value equality (rejects bool-for-int & float-for-int; R10-P1-4)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if len(a) != len(b):
            return False
        for k, v in a.items():
            if k not in b or not _strict_exact_equal(v, b[k]):
                return False
        return True
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_strict_exact_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return math.isfinite(a) and math.isfinite(b) and (a == b)
    return a == b


# ---------------------------------------------------------------------------
# Exact Directional Paired Wilcoxon Signed-Rank + Holm-Bonferroni
# ---------------------------------------------------------------------------


def _paired_wilcoxon_signed_rank(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    *,
    u_a: Optional[Sequence[float]] = None,
    u_b: Optional[Sequence[float]] = None,
) -> dict[str, Any]:
    """
    Exact two-sided paired Wilcoxon signed-rank test with scale-relative AND uncertainty-propagated
    zero-tie filtering applied BEFORE ALL directional statistics (mean, median, W+) (R8-P0-6 & R9-P0-6):
      pair `i` is retained as nonzero ONLY IF `|a_i - b_i| > max(1e-12, 1e-10*(|a_i|+|b_i|), 4*(u_a_i+u_b_i))`,
      otherwise set to exact `0.0` before computing directional `mean_diff`, `median_diff`, and signed ranks.
      Raw unfiltered descriptive mean/median are preserved separately (`raw_mean_diff`, `raw_median_diff`).
    """
    a_arr = np.asarray(a_vals, dtype=np.float64)
    b_arr = np.asarray(b_vals, dtype=np.float64)
    arr = a_arr - b_arr
    raw_mean_d = float(np.mean(arr)) if arr.size else 0.0
    raw_med_d = float(np.median(arr)) if arr.size else 0.0
    filt = np.zeros(arr.size, dtype=np.float64)
    nz: list[float] = []
    for idx in range(arr.size):
        di = float(arr[idx])
        sc_i = abs(float(a_arr[idx])) + abs(float(b_arr[idx]))
        unc_i = (0.0 if u_a is None else float(u_a[idx])) + (0.0 if u_b is None else float(u_b[idx]))
        tau_i = max(1e-12, 1e-10 * sc_i, 4.0 * unc_i)
        if abs(di) > tau_i:
            filt[idx] = di
            nz.append(di)
    mean_d = float(np.mean(filt)) if filt.size else 0.0
    med_d = float(np.median(filt)) if filt.size else 0.0
    m = len(nz)
    if m == 0:
        return {
            "n": int(arr.size),
            "m_nonzero": 0,
            "w_plus": 0.0,
            "w_max": 0.0,
            "p_two_sided": 1.0,
            "mean_diff": mean_d,
            "median_diff": med_d,
            "raw_mean_diff": raw_mean_d,
            "raw_median_diff": raw_med_d,
            "favorable_direction": False,
        }

    abs_vals = [abs(x) for x in nz]
    order = sorted(range(m), key=lambda idx: abs_vals[idx])
    two_ranks = [0] * m
    i = 0
    while i < m:
        j = i
        while j + 1 < m and abs(abs_vals[order[j + 1]] - abs_vals[order[i]]) <= max(
            1e-12, 1e-10 * max(abs_vals[order[j + 1]], abs_vals[order[i]])
        ):
            j += 1
        tr = i + j + 2
        for k in range(i, j + 1):
            two_ranks[order[k]] = tr
        i = j + 1

    w_plus_2 = sum(two_ranks[idx] for idx in range(m) if nz[idx] > 0.0)
    total_2 = sum(two_ranks)
    w_stat_2 = min(w_plus_2, total_2 - w_plus_2)

    dp = [0] * (total_2 + 1)
    dp[0] = 1
    cur_max = 0
    for r2 in two_ranks:
        for s in range(cur_max, -1, -1):
            dp[s + r2] += dp[s]
        cur_max += r2
    tail_count = sum(dp[: w_stat_2 + 1])
    p_two = min(1.0, 2.0 * float(tail_count) / float(1 << m))
    w_plus = float(w_plus_2) / 2.0
    w_max = float(total_2) / 2.0
    favorable = bool((mean_d > 0.0) and (med_d > 0.0) and (w_plus > 0.5 * w_max))
    return {
        "n": int(arr.size),
        "m_nonzero": int(m),
        "w_plus": w_plus,
        "w_max": w_max,
        "p_two_sided": float(p_two),
        "mean_diff": mean_d,
        "median_diff": med_d,
        "raw_mean_diff": raw_mean_d,
        "raw_median_diff": raw_med_d,
        "favorable_direction": favorable,
    }


def _exact_wilcoxon_signed_rank_twosided(diffs: Sequence[float]) -> dict[str, Any]:
    return _paired_wilcoxon_signed_rank(diffs, [0.0] * len(diffs))


def _holm_adjust(pvals: Sequence[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda kv: kv[1])
    adj = [0.0] * m
    running = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * float(m - rank))
        running = max(running, val)
        adj[orig_idx] = running
    return adj


def _apply_holm_family(contrasts: dict[str, dict[str, Any]], *, alpha: float = 0.01) -> dict[str, dict[str, Any]]:
    keys = list(contrasts.keys())
    p_holms = _holm_adjust([contrasts[k]["p_two_sided"] for k in keys])
    for k, ph in zip(keys, p_holms):
        contrasts[k]["p_holm"] = float(ph)
        contrasts[k]["passed_directional_holm"] = bool(
            contrasts[k]["favorable_direction"] and (float(ph) < float(alpha))
        )
    return contrasts


def _wilcoxon_favorable_pass(
    entry: dict[str, Any], *, alpha: float = 0.01, expected_n: Optional[int] = None
) -> bool:
    """Fail-closed directional inferential check enforcing valid probability bounds & sample size."""
    p_two = float(entry.get("p_two_sided", -1.0))
    p_holm = float(entry.get("p_holm", -1.0))
    n_obs = int(entry.get("n", 0))
    if expected_n is not None and n_obs != expected_n:
        return False
    if not (math.isfinite(p_two) and 0.0 <= p_two <= 1.0 and math.isfinite(p_holm) and 0.0 <= p_holm <= 1.0):
        return False
    if p_holm + 1e-15 < p_two:
        return False
    return bool(
        entry.get("favorable_direction", False)
        and float(entry.get("mean_diff", -1.0)) > 0.0
        and float(entry.get("median_diff", -1.0)) > 0.0
        and float(entry.get("w_plus", 0.0)) > 0.5 * float(entry.get("w_max", 0.0))
        and p_holm < float(alpha)
    )


# ---------------------------------------------------------------------------
# Unbypassable Provenance, Seed Manifest, Birth World & Transplant Helpers
# ---------------------------------------------------------------------------


def _verify_seed_disjointness() -> dict[str, Any]:
    ordered_schedules: dict[str, list[int]] = {
        "validation": list(VALIDATION_SEEDS),
        "legacy_burg": list(LEGACY_BURG_SEEDS),
        "dry_f1": list(DRY_RUN_F1_SEEDS),
        "dry_f2": list(DRY_RUN_F2_SEEDS),
        "dry_f3": list(DRY_RUN_F3_SEEDS),
        "conf_f1_block1": list(CONF_F1_BLOCK1_SEEDS),
        "conf_f1_block2": list(CONF_F1_BLOCK2_SEEDS),
        "conf_f2": list(CONF_F2_SEEDS),
        "conf_f3": list(CONF_F3_SEEDS),
    }
    sets: dict[str, set[int]] = {}
    for k, seq in ordered_schedules.items():
        s = set(seq)
        _check(len(s) == len(seq), f"Duplicate seeds inside schedule '{k}'")
        sets[k] = s
    names = list(ordered_schedules.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ov = sets[names[i]] & sets[names[j]]
            _check(not ov, f"Seed overlap between {names[i]} and {names[j]}: {sorted(ov)}")
    _check(list(CONF_F1_SEEDS) == ordered_schedules["conf_f1_block1"] + ordered_schedules["conf_f1_block2"], "CONF_F1 block split mismatch")
    seed_manifest_hash = _sha256_bytes(
        json.dumps(ordered_schedules, sort_keys=True, separators=(",", ":")).encode("ascii")
    )
    return {
        "counts": {k: len(v) for k, v in ordered_schedules.items()},
        "seed_manifest_sha256": seed_manifest_hash,
    }


def _collect_source_hashes() -> dict[str, str]:
    loaded_path = Path(inspect.getfile(sensor_mod)).resolve()
    _check(loaded_path == SENSOR_MODULE_PATH.resolve(), "Loaded sensor module path mismatch!")
    return {
        "sensor_module_sha256": _sha256_file(SENSOR_MODULE_PATH),
        "test_module_sha256": _sha256_file(TEST_MODULE_PATH),
        "preregistration_sha256": _sha256_file(PREREG_PATH),
        "driver_sha256": _sha256_file(SCRIPT_PATH),
    }


def _git_provenance(*, require_head_blob_match: bool = False) -> dict[str, Any]:
    def _git_text(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

    head = _git_text("rev-parse", "HEAD")
    branch = _git_text("rev-parse", "--abbrev-ref", "HEAD")
    porcelain = _git_text("status", "--porcelain=v1", "--untracked-files=all")
    dirty = bool(porcelain)
    diff_existing = _git_text("diff", "--name-only", BASE_PIN, "--", "zero_nn/")
    existing_at_pin = set(_git_text("ls-tree", "-r", "--name-only", BASE_PIN, "--", "zero_nn/").splitlines())
    changed_protected = sorted(set(diff_existing.splitlines()) & existing_at_pin)
    _check(not changed_protected, f"Protected existing zero_nn modules modified: {changed_protected}")

    head_blob_matches: dict[str, bool] = {}
    for label, fpath in CORE_TRACKED_FILES.items():
        rel = fpath.resolve().relative_to(ROOT.resolve()).as_posix()
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "cat-file", "blob", f"HEAD:{rel}"],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            head_blob_matches[label] = False
        else:
            head_blob_matches[label] = (_sha256_bytes(proc.stdout) == _sha256_file(fpath))
    all_blobs_match = all(head_blob_matches.values())
    if require_head_blob_match:
        _check(not dirty, "Refusing confirmatory execution on dirty git tree (porcelain --untracked-files=all non-empty)!")
        _check(all_blobs_match, f"Core tracked files do not match HEAD blobs: {head_blob_matches}")
    return {
        "git_head": head,
        "git_branch": branch,
        "git_dirty_at_run": dirty,
        "base_pin": BASE_PIN,
        "protected_zero_nn_edits": changed_protected,
        "head_blob_matches": head_blob_matches,
        "all_core_files_match_head_blob": all_blobs_match,
    }


def _check_zero_local_paths(payload_text: str) -> None:
    for nd in ("/" + "Users/", "/" + "home/", "C:\\Users\\"):
        _check(nd not in payload_text, f"Local workstation path needle {nd!r} leaked into receipt!")


def _make_birth_world(
    seed: int, *, N: int = 24, D: int = 12
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.random.Generator, float]:
    rng = np.random.default_rng(int(seed))
    X_init = _unit_rows(rng.standard_normal((N, D)))
    K0 = np.maximum(X_init @ X_init.T, 0.0) * 0.02
    np.fill_diagonal(K0, 0.0)
    cfg = LivingSensorConfig()
    Z0, binfo = solve_burg_anchors_pure_np(
        K0,
        dim=D,
        alpha_burg=cfg.alpha_burg,
        eps_anc_scale=cfg.eps_anc_scale,
        gamma_mean=cfg.gamma_mean,
        d0_norm=cfg.d0_norm,
        coupling_norm_mode=cfg.coupling_norm_mode,
        steps=1000,
        dt=0.25,
        tol=1e-6,
        Z_init=X_init,
    )
    _check(bool(binfo["converged"]), f"Birth solver did not converge on seed={seed}: {binfo['max_endogenous_tangent']:.3e}")
    probe_sensor = LivingZeroNNPerturbationSensor(Z0, K0, config=cfg)
    actual_res = probe_sensor.endogenous_equilibrium_residual()
    _check(actual_res < 2e-6, f"Birth streaming equilibrium residual too high on seed={seed}: {actual_res:.3e}")
    return Z0, K0, X_init, rng, float(actual_res)


def _make_isolated_transplant(
    src: LivingZeroNNPerturbationSensor,
    *,
    Z_ref: np.ndarray,
    K_ref: np.ndarray,
    P_hist_canon: np.ndarray,
    mode: str,
) -> tuple[LivingZeroNNPerturbationSensor, float, float]:
    pre_p_gap = float(np.linalg.norm(src.P_hist - P_hist_canon, ord="fro"))
    _check(pre_p_gap < 1e-11, f"Transplant {mode} pre-canonical P_hist gap too large: {pre_p_gap:.3e}")
    t = src.clone()
    t.Z[:, :] = Z_ref
    t.P_hist[:, :] = P_hist_canon
    if mode == "KA_only":
        t.f_site[:] = 0.0
        t.s_site[:] = 0.0
    elif mode == "K_only":
        t.A[:, :] = 0.0
        t.f_site[:] = 0.0
        t.s_site[:] = 0.0
    elif mode == "A_only":
        t.K[:, :] = K_ref
        t.f_site[:] = 0.0
        t.s_site[:] = 0.0
    elif mode == "trace_only":
        t.K[:, :] = K_ref
        t.A[:, :] = 0.0
    elif mode == "matched_null":
        t.K[:, :] = K_ref
        t.A[:, :] = 0.0
        t.f_site[:] = 0.0
        t.s_site[:] = 0.0
    else:
        raise ValueError(f"Unknown transplant mode: {mode}")

    z_gap = float(np.linalg.norm(t.Z - Z_ref, ord="fro"))
    _check(z_gap == 0.0, f"Transplant {mode} Z_gap != 0.0")
    _check(float(np.linalg.norm(t.P_hist - P_hist_canon, ord="fro")) == 0.0, f"Transplant {mode} P_hist_gap != 0.0")
    if mode in ("A_only", "trace_only", "matched_null"):
        _check(float(np.linalg.norm(t.K - K_ref, ord="fro")) == 0.0, f"Transplant {mode} K not reset to K_ref")
    if mode in ("K_only", "trace_only", "matched_null"):
        _check(float(np.linalg.norm(t.A, ord="fro")) == 0.0, f"Transplant {mode} A not zeroed")
    if mode != "trace_only":
        _check(
            float(np.linalg.norm(t.f_site)) == 0.0 and float(np.linalg.norm(t.s_site)) == 0.0,
            f"Transplant {mode} traces not zeroed",
        )
    return t, z_gap, pre_p_gap


def _clone_frozen_probe_from_living(src: LivingZeroNNPerturbationSensor) -> LivingZeroNNPerturbationSensor:
    """
    Genuine history-preserving frozen-probe control (R3-P1-6):
    Preserves the exact evolved living state `(Z, K, A, P_hist, f_site, s_site)` while setting
    `eta_k=0.0, eta_a=0.0, gamma_a=0.0` so `(K, A)` stay bit-frozen (`dK/dt == 0, dA/dt == 0`)
    during the probe window while continuing to conduct the already-learned bonds.
    """
    cfg_fp = replace(src.config, eta_k=0.0, eta_a=0.0, gamma_a=0.0)
    obj = LivingZeroNNPerturbationSensor(src.Z, src.K, config=cfg_fp, _exact_copy=True)
    obj.A[:, :] = src.A
    obj.P_hist[:, :] = src.P_hist
    obj.f_site[:] = src.f_site
    obj.s_site[:] = src.s_site
    obj.eps_anc = float(src.eps_anc)
    obj.sim_time = float(src.sim_time)
    obj.ticks = int(src.ticks)
    obj.total_info_gain = float(src.total_info_gain)
    obj.total_step_caps = int(src.total_step_caps)
    return obj


def _probe_checked(
    sensor: LivingZeroNNPerturbationSensor,
    q: np.ndarray,
    *,
    dt: float = 0.1,
    n_steps: int = 80,
    readout_mode: str = "module92",
    require_third_site_cv: bool = True,
    measurement_noise_std: float = 0.0,
    noise_rng: Optional[np.random.Generator] = None,
) -> Any:
    d_pre = sensor.state_digest()
    out = sensor.probe_perturbation(
        q,
        dt=dt,
        n_steps=n_steps,
        readout_mode=readout_mode,
        require_third_site_cv=require_third_site_cv,
        measurement_noise_std=measurement_noise_std,
        noise_rng=noise_rng,
    )
    d_post = sensor.state_digest()
    _check(d_pre == d_post, "Fail-closed 0-bit mutation check FAILED during probe_perturbation!")
    return out


def _probe_paired_checked(
    sensor: LivingZeroNNPerturbationSensor,
    q: np.ndarray,
    *,
    dt: float = 0.1,
    n_steps: int = 80,
    require_third_site_cv: bool = True,
    measurement_noise_std: float = 0.0,
    noise_rng: Optional[np.random.Generator] = None,
) -> Any:
    d_pre = sensor.state_digest()
    out = sensor.probe_perturbation_paired_readouts(
        q,
        dt=dt,
        n_steps=n_steps,
        require_third_site_cv=require_third_site_cv,
        measurement_noise_std=measurement_noise_std,
        noise_rng=noise_rng,
    )
    d_post = sensor.state_digest()
    _check(d_pre == d_post, "Fail-closed 0-bit mutation check FAILED during probe_perturbation_paired_readouts!")
    w_diff = abs(float(np.sum(out.frontier.site_weights)) - float(np.sum(out.flat_gain_matched.site_weights)))
    _check(w_diff <= 1e-13, f"Paired readout L1 weight mismatch: {w_diff:.3e}")
    return out


# ---------------------------------------------------------------------------
# Common Scoring Rules & Shared Aggregation Functions
# ---------------------------------------------------------------------------


def _safe_norm(v: np.ndarray) -> float:
    """Overflow/underflow-safe Euclidean norm (zero x.dot(x) overflow warnings across [1e-307, 1e+307])."""
    if v.size == 0:
        return 0.0
    vmax = float(np.max(np.abs(v)))
    if vmax == 0.0:
        return 0.0
    if not math.isfinite(vmax):
        return float("inf")
    return vmax * float(np.linalg.norm(v / vmax))


def _decision_sign(val: float, valid: bool, deadzone: float = 1e-15) -> int:
    if not valid:
        return -2
    if val > deadzone:
        return 1
    if val < -deadzone:
        return -1
    return 0


def _canonical_train_contrast_cos(ip_tr: float, dn01: float, dn005: float) -> tuple[Optional[str], float]:
    """
    Exact pure-multiplicative 60-digit Decimal cross-resolution Cauchy-Schwarz & cosine scorer (R14-P0-4):
      - ZERO additive slack: |ip_tr| <= dn01 * dn005 * (1 + 1e-12) for ALL dn01, dn005 >= 0.
      - Conservative sub-resolution handling: if dn01 <= 1e-12 or dn005 <= 1e-12, returns exact 0.0 (counts as reversal).
    """
    with localcontext() as ctx:
        ctx.prec = 60
        ctx.Emax = 10 ** 9
        ctx.Emin = -(10 ** 9)
        ip_d = Decimal.from_float(float(ip_tr))
        d1_d = Decimal.from_float(float(dn01))
        d2_d = Decimal.from_float(float(dn005))
        prod_d = d1_d * d2_d
        if abs(ip_d) > prod_d * (Decimal(1) + Decimal("1e-12")):
            return f"train_contrast_inner ({ip_tr}) violates pure multiplicative Cauchy-Schwarz <= {float(prod_d)}", 0.0
        if dn01 <= 1e-12 or dn005 <= 1e-12:
            return None, 0.0
        cos_f = float(ip_d / prod_d)
        if not math.isfinite(cos_f):
            return "train_contrast_cos overflowed float64", 0.0
        return None, cos_f


def _strict_winner_acc(
    cmat_rows: Sequence[Sequence[Optional[float]]],
    pmask: Sequence[bool],
    emask: Sequence[bool],
) -> float:
    """Canonical strict-winner 4-way accuracy with 1e-12 margin (strictly > all 1e-13 validation tolerances)."""
    ok = 0
    for i in range(4):
        if emask[i] and pmask[i] and cmat_rows[i][i] is not None:
            s_ii = float(cmat_rows[i][i])
            rivals = [
                float(cmat_rows[i][j])
                for j in range(4)
                if j != i and pmask[j] and cmat_rows[i][j] is not None
            ]
            if (not rivals) or (s_ii > max(rivals) + 1e-12):
                ok += 1
    return float(ok) / 4.0


def _build_qr_basis_k(vecs: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Exact rank-preserving QR for k ambient vectors -> orthonormal Q (M, r) and R (k, k) with exact dup/zero preservation."""
    n = len(vecs)
    M = vecs[0].size
    cols = [v.reshape(-1).astype(np.float64, copy=False) for v in vecs]
    canon: list[int] = []
    uniq_idx: list[int] = []
    for i, c in enumerate(cols):
        if not bool(np.any(c)):
            canon.append(-1)
            continue
        found = -1
        for ui in uniq_idx:
            if np.array_equal(c, cols[ui]):
                found = ui
                break
        if found >= 0:
            canon.append(found)
        else:
            canon.append(i)
            uniq_idx.append(i)
    if not uniq_idx:
        return np.zeros((M, 0), dtype=np.float64), np.zeros((n, n), dtype=np.float64)
    X_u = np.column_stack([cols[i] for i in uniq_idx])
    Q_u, R_u = np.linalg.qr(X_u, mode="reduced")
    r = Q_u.shape[1]
    R_full = np.zeros((n, n), dtype=np.float64)
    pos_map = {ui: p for p, ui in enumerate(uniq_idx)}
    for i in range(n):
        if canon[i] >= 0:
            R_full[:r, i] = R_u[:, pos_map[canon[i]]]
    return Q_u, R_full


def _build_order_euclidean_witness(
    r1a: np.ndarray,
    r1b: np.ndarray,
    r2a: np.ndarray,
    r2b: np.ndarray,
) -> np.ndarray:
    """
    Construct exact 2-stage ambient-difference-first Kahan-Parlett Euclidean order witness `R_ord` (4x4) (R14-P0-1):
      - Stage 1 constructs `q_0 = (r1a - r1b) / ||r1a - r1b||` FIRST from the exact ambient difference (ZERO
        QR subtraction cancellation on nearly coincident training columns!) and `q_1` from the Kahan-Parlett
        re-orthogonalized midpoint `0.5*r1a + 0.5*r1b`, placing `(r1a, r1b)` exclusively in rows 0..1
        (`R_ord[2:, :2] == 0.0`, `R_ord[1, 0] == R_ord[1, 1] == m_orth` bit-exact so `u0 - u1` has exact zero
        component along `q_1, q_2, q_3`!). `R_ord[:, :2]` depends EXCLUSIVELY on `(r1a, r1b)`.
      - Stage 2 encodes `(r2a, r2b)` in rows 0..3 with exact zero & duplicate preservation across all 4 columns.
    """
    c0 = r1a.reshape(-1).astype(np.float64, copy=False)
    c1 = r1b.reshape(-1).astype(np.float64, copy=False)
    c2 = [r2a.reshape(-1).astype(np.float64, copy=False), r2b.reshape(-1).astype(np.float64, copy=False)]
    M = c0.size
    R_ord = np.zeros((4, 4), dtype=np.float64)

    nz0 = bool(np.any(c0))
    nz1 = bool(np.any(c1))
    if (not nz0) and (not nz1):
        Q_tr = np.zeros((M, 0), dtype=np.float64)
    elif nz0 and nz1 and np.array_equal(c0, c1):
        n0 = _safe_norm(c0)
        q0 = c0 / n0
        Q_tr = q0[:, None]
        R_ord[0, 0] = n0
        R_ord[0, 1] = n0
    elif (not nz0) and nz1:
        n1 = _safe_norm(c1)
        q0 = -c1 / n1
        Q_tr = q0[:, None]
        R_ord[0, 0] = 0.0
        R_ord[0, 1] = -n1
    elif nz0 and (not nz1):
        n0 = _safe_norm(c0)
        q0 = c0 / n0
        Q_tr = q0[:, None]
        R_ord[0, 0] = n0
        R_ord[0, 1] = 0.0
    else:
        D_amb = c0 - c1
        dn_amb = _safe_norm(D_amb)
        q0 = D_amb / dn_amb
        M_amb = 0.5 * c0 + 0.5 * c1
        m_par = float(np.dot(q0, M_amb))
        m_res = M_amb - m_par * q0
        dm = float(np.dot(q0, m_res))
        m_par = m_par + dm
        m_res = m_res - dm * q0
        m_orth = _safe_norm(m_res)
        if m_orth > 0.0:
            q1 = m_res / m_orth
            Q_tr = np.column_stack([q0, q1])
        else:
            Q_tr = q0[:, None]
        R_ord[0, 0] = m_par + 0.5 * dn_amb
        R_ord[1, 0] = m_orth
        R_ord[0, 1] = m_par - 0.5 * dn_amb
        R_ord[1, 1] = m_orth

    k_tr = Q_tr.shape[1]
    res_cols: list[np.ndarray] = []
    exact_match: list[int] = [-1, -1]
    for i in range(2):
        xe = c2[i]
        if not bool(np.any(xe)):
            exact_match[i] = -2
            res_cols.append(np.zeros_like(xe))
            continue
        if np.array_equal(xe, c0):
            R_ord[:, 2 + i] = R_ord[:, 0]
            exact_match[i] = 0
            res_cols.append(np.zeros_like(xe))
            continue
        if np.array_equal(xe, c1):
            R_ord[:, 2 + i] = R_ord[:, 1]
            exact_match[i] = 1
            res_cols.append(np.zeros_like(xe))
            continue
        if k_tr > 0:
            rp = Q_tr.T @ xe
            xr = xe - Q_tr @ rp
            dr = Q_tr.T @ xr
            rp = rp + dr
            xr = xr - Q_tr @ dr
            R_ord[:k_tr, 2 + i] = rp
            res_cols.append(xr)
        else:
            res_cols.append(xe.copy())

    _, R_eo = _build_qr_basis_k(res_cols)
    for i in range(2):
        if exact_match[i] != -1:
            continue
        if i == 1 and exact_match[0] == -1 and np.array_equal(c2[1], c2[0]):
            R_ord[:, 3] = R_ord[:, 2]
        else:
            R_ord[2:, 2 + i] = R_eo[:, i]
    return R_ord


def _canonical_order_metrics_from_witness(
    R_ord: np.ndarray,
    valid_flags: Sequence[bool],
) -> dict[str, Any]:
    """
    Single shared exact 60-digit Decimal Euclidean-witness order scorer used identically by BOTH producer
    and validator (v15, closes R13-P0-1/2, R13-P1-5, and R14-P0-1 condition-aware deadzone with 0.0 parity).
    """
    with localcontext() as ctx:
        ctx.prec = 60
        ctx.Emax = 10 ** 9
        ctx.Emin = -(10 ** 9)
        u = [[Decimal.from_float(float(R_ord[r, c])) for r in range(4)] for c in range(4)]

        def _dot_d(a: list[Decimal], b: list[Decimal]) -> Decimal:
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]

        def _sub_d(a: list[Decimal], b: list[Decimal]) -> list[Decimal]:
            return [a[k] - b[k] for k in range(4)]

        half = Decimal("0.5")
        floor_d = Decimal("1e-12")
        zero_d = Decimal(0)
        dec_floor_d = Decimal("1e-15")
        unc_eps_d = Decimal("1e-13")

        raw_sq_d = [_dot_d(u[p], u[p]) for p in range(4)]
        D_d = _sub_d(u[0], u[1])
        d2a_d = _sub_d(u[2], u[0])
        d2b_d = _sub_d(u[3], u[1])
        basis_d = (u[0], D_d, d2a_d, d2b_d)

        G4 = [[0.0] * 4 for _ in range(4)]
        for a in range(4):
            for b in range(a, 4):
                v_ab = float(_dot_d(basis_d[a], basis_d[b]))
                G4[a][b] = v_ab
                G4[b][a] = v_ab

        raw_norms_sq = [float(raw_sq_d[p]) for p in range(4)]
        dn_sq_d = _dot_d(D_d, D_d)
        dn_d = dn_sq_d.sqrt() if dn_sq_d > zero_d else zero_d
        n0_d = raw_sq_d[0].sqrt() if raw_sq_d[0] > zero_d else zero_d
        n1_d = raw_sq_d[1].sqrt() if raw_sq_d[1] > zero_d else zero_d
        sc_ref_d = max(half * (n0_d + n1_d), floor_d)
        rn_sq_d = half * (_dot_d(d2a_d, d2a_d) + _dot_d(d2b_d, d2b_d))
        rn_d = rn_sq_d.sqrt() if rn_sq_d > zero_d else zero_d

        if dn_d == zero_d:
            sa_d = zero_d
            sb_d = zero_d
            rm_d = zero_d
            tau_ab2_d = dec_floor_d
            tau_ba2_d = dec_floor_d
        else:
            mid_d = [half * (u[0][k] + u[1][k]) for k in range(4)]
            v2_m = _sub_d(u[2], mid_d)
            v3_m = _sub_d(u[3], mid_d)
            sa_d = _dot_d(v2_m, D_d) / dn_d
            sb_d = _dot_d(v3_m, D_d) / dn_d
            rm_d = _dot_d(_sub_d(u[2], u[3]), D_d) / dn_d
            # Condition-aware float64 projection uncertainty deadzone (closes R14-P0-1 even under dense O(D) rotations!):
            dist2_d = _dot_d(v2_m, v2_m).sqrt() if _dot_d(v2_m, v2_m) > zero_d else zero_d
            dist3_d = _dot_d(v3_m, v3_m).sqrt() if _dot_d(v3_m, v3_m) > zero_d else zero_d
            cond_scale_d = unc_eps_d * (n0_d + n1_d) / dn_d
            tau_ab2_d = max(dec_floor_d, cond_scale_d * (dist2_d + dn_d))
            tau_ba2_d = max(dec_floor_d, cond_scale_d * (dist3_d + dn_d))

        scm_d = rm_d / sc_ref_d
        snr_d = rm_d / max(rn_d, floor_d)

        dn_c = float(dn_d)
        sc_ref_c = float(sc_ref_d)
        rn_c = float(rn_d)
        sa_c = float(sa_d)
        sb_c = float(sb_d)
        rm_c = float(rm_d)
        scm_c = float(scm_d)
        snr_c = float(snr_d)
        train_ok = bool(valid_flags[0] and valid_flags[1] and (dn_c > 1e-9))
        d0 = (-2 if not (train_ok and valid_flags[2]) else (1 if sa_d > tau_ab2_d else (-1 if sa_d < -tau_ab2_d else 0)))
        d1 = (-2 if not (train_ok and valid_flags[3]) else (1 if sb_d > tau_ba2_d else (-1 if sb_d < -tau_ba2_d else 0)))

    sep = bool(train_ok and (d0 == 1) and (d1 == -1))
    return {
        "order_diff_gram_4x4": G4,
        "raw_norms_sq": raw_norms_sq,
        "blind_sep": sep,
        "heldout_decision_vec": [int(d0), int(d1)],
        "diff_norm": dn_c,
        "scale_ref": sc_ref_c,
        "rep_noise_norm": rn_c,
        "s_ab2": sa_c,
        "s_ba2": sb_c,
        "replicable_order_margin": rm_c,
        "scale_inv_order_margin": scm_c,
        "blind_snr": snr_c,
    }


def _clean_unit_5d_from_col(col8: np.ndarray) -> list[float]:
    """Single shared 5D unit-witness conversion from an 8D clean eval witness column (R13-P1-2 exact unification)."""
    en = _safe_norm(col8)
    bn = _safe_norm(col8[4:])
    wc = np.array(
        [col8[0] / en, col8[1] / en, col8[2] / en, col8[3] / en, bn / en],
        dtype=np.float64,
    )
    wcn = _safe_norm(wc)
    wc = wc / wcn
    return [float(x) for x in wc]


def _build_donor_euclidean_witness(
    reps_1: Sequence[np.ndarray],
    reps_2: Sequence[np.ndarray],
    pmask: Sequence[bool],
    emask: Sequence[bool],
    rel_mats: Sequence[np.ndarray],
    fix_mats: Sequence[np.ndarray],
) -> tuple[np.ndarray, list[Optional[list[float]]], list[Optional[list[float]]]]:
    """
    Construct exact 2-stage Kahan-Parlett re-orthogonalized Householder QR Euclidean donor witness:
      - `R_clean` (8x8): prototypes in rows 0..3 (`R_clean[4:, :4] == 0`), evals in rows 0..7;
      - Minimal ULP floor preservation (R13-P1-3): ambient-valid vectors (`||v|| > 1e-12`) stay strictly
        `> 1e-12` after QR without changing permutation-invariant `pmask`/`emask` or `R_clean[:4, 4+i]`;
      - `W_rel`, `W_fix` (4x5): unit vectors `w_i` in R^5 (`w_i[4] >= 0`, `||w_i||_2 == 1`) with overflow-
        and underflow-safe normalization for EVERY finite nonzero noisy realization (R13-P1-1), and bit-exact
        shared clean 5D coordinates whenever `mats[i]` equals `r2_clean[i]` (R13-P1-2).
    """
    r1_clean = [reps_1[j] if pmask[j] else np.zeros_like(reps_1[j]) for j in range(4)]
    r2_clean = [reps_2[i] if emask[i] else np.zeros_like(reps_2[i]) for i in range(4)]
    Q_p, R_p = _build_qr_basis_k(r1_clean)
    k_p = Q_p.shape[1]
    R_clean = np.zeros((8, 8), dtype=np.float64)
    # Preserve exact > 1e-12 floor on unique valid prototype columns before duplicate copying (R13-P1-3)!
    for j in range(4):
        if not pmask[j]:
            R_clean[:4, j] = 0.0
            continue
        dup_p = next((l for l in range(j) if pmask[l] and np.array_equal(r1_clean[j], r1_clean[l])), -1)
        if dup_p >= 0:
            R_clean[:4, j] = R_clean[:4, dup_p]
        else:
            col_p = R_p[:, j].copy()
            for _ in range(32):
                if _safe_norm(col_p) > 1e-12:
                    break
                col_p *= math.nextafter(1.0, math.inf)
            _check(_safe_norm(col_p) > 1e-12, f"Valid donor prototype {j} failed witness norm floor postcondition")
            R_clean[:4, j] = col_p

    X_res_cols: list[np.ndarray] = []
    for i in range(4):
        xe = r2_clean[i].reshape(-1).astype(np.float64, copy=False)
        if k_p > 0 and emask[i]:
            # Column-by-column dgemv guarantees bit-exact permutation invariance across all BLAS backends!
            rp = Q_p.T @ xe
            xr = xe - Q_p @ rp
            dr = Q_p.T @ xr
            rp = rp + dr
            xr = xr - Q_p @ dr
            R_clean[:k_p, 4 + i] = rp
            X_res_cols.append(xr)
        else:
            X_res_cols.append(xe.copy())
    _, R_eo = _build_qr_basis_k(X_res_cols)
    for i in range(4):
        if not emask[i]:
            R_clean[:, 4 + i] = 0.0
        else:
            dup = next((l for l in range(i) if emask[l] and np.array_equal(r2_clean[i], r2_clean[l])), -1)
            if dup >= 0:
                R_clean[:, 4 + i] = R_clean[:, 4 + dup]
            else:
                R_clean[4:, 4 + i] = R_eo[:, i]
                # Verified permutation-invariant > 1e-12 floor preservation postcondition (R13-P1-3 & R14-P1-1):
                # Step 1 uses ONLY permutation-invariant (n_par, n_xr) -> R_clean[:4, 4+i] stays bit-exact under any permutation!
                n_par = _safe_norm(R_clean[:4, 4 + i])
                n_xr = _safe_norm(X_res_cols[i])
                n_xr_lb = n_xr * (1.0 - 1e-13)
                if n_xr < 0.25e-12:
                    for _ in range(64):
                        if _safe_norm(np.array([n_par, n_xr_lb], dtype=np.float64)) > 1e-12:
                            break
                        R_clean[:4, 4 + i] *= math.nextafter(1.0, math.inf)
                        n_par = _safe_norm(R_clean[:4, 4 + i])
                # Step 2 touches ONLY R_clean[4:, 4+i] if n_xr >= 0.25e-12 and R_eo dipped below floor!
                if _safe_norm(R_clean[:, 4 + i]) <= 1e-12:
                    n_orth = _safe_norm(R_clean[4:, 4 + i])
                    if n_orth > 0.0:
                        tgt2 = math.nextafter(math.nextafter(1e-12, math.inf), math.inf)
                        need_orth = max(n_xr, math.sqrt(max(0.0, (tgt2 - n_par) * (tgt2 + n_par))))
                        R_clean[4:, 4 + i] *= need_orth / n_orth
                        for _ in range(32):
                            if _safe_norm(R_clean[:, 4 + i]) > 1e-12:
                                break
                            R_clean[4:, 4 + i] *= (1.0 + 1e-15)
                _check(_safe_norm(R_clean[:, 4 + i]) > 1e-12, f"Valid donor eval {i} failed witness norm floor postcondition")

    def _noisy_witness(mats: Sequence[np.ndarray]) -> list[Optional[list[float]]]:
        out: list[Optional[list[float]]] = [None, None, None, None]
        for i in range(4):
            if not emask[i]:
                continue
            if np.array_equal(mats[i], r2_clean[i]):
                # Exact zero-noise unification (R13-P1-2): identical 5D unit coordinates as clean!
                out[i] = _clean_unit_5d_from_col(R_clean[:, 4 + i])
                continue
            v = mats[i].reshape(-1).astype(np.float64, copy=False)
            vmax = float(np.max(np.abs(v)))
            if not math.isfinite(vmax):
                raise RuntimeError(f"Non-finite noisy donor eval {i}")
            if vmax == 0.0:
                # Measure-zero exact cancellation fallback: orthogonal unit witness -> 0.0 cosine vs all prototypes (R13-P1-1)!
                out[i] = [0.0, 0.0, 0.0, 0.0, 1.0]
                continue
            # Scale by vmax before norm so ANY finite nonzero noisy vector (even < 1e-12 or > 1e150) normalizes cleanly!
            vs = v / vmax
            u = vs / float(np.linalg.norm(vs))
            w = np.zeros(5, dtype=np.float64)
            if k_p > 0:
                wp = Q_p.T @ u
                res = u - Q_p @ wp
                dwp = Q_p.T @ res
                wp = wp + dwp
                res = res - Q_p @ dwp
                w[:k_p] = wp
                w[4] = float(np.linalg.norm(res))
            else:
                w[4] = 1.0
            wn = _safe_norm(w)
            _check(wn > 0.0 and math.isfinite(wn), "Non-finite noisy Euclidean witness norm")
            w = w / wn
            out[i] = [float(x) for x in w]
        return out

    return R_clean, _noisy_witness(rel_mats), _noisy_witness(fix_mats)


def _canonical_donor_metrics_from_witness(
    R_clean: np.ndarray,
    W_rel: Sequence[Optional[Sequence[float]]],
    W_fix: Sequence[Optional[Sequence[float]]],
    pmask: Sequence[bool],
    emask: Sequence[bool],
) -> dict[str, Any]:
    """
    Single shared canonical Euclidean-witness donor scorer used identically by BOTH producer
    and validator (v14, guarantees 0.0 bit-exact parity, overflow-safe G8 symmetry, and exact
    clean/zero-noise 5D unit-witness unification).
    """
    G8 = [[0.0] * 8 for _ in range(8)]
    for a in range(8):
        for b in range(a, 8):
            val_ab = float(np.dot(R_clean[:, a], R_clean[:, b]))
            G8[a][b] = val_ab
            G8[b][a] = val_ab
    pnorms_c = [_safe_norm(R_clean[:4, j]) for j in range(4)]
    enorms_c = [_safe_norm(R_clean[:, 4 + i]) for i in range(4)]
    p_sc = max(pnorms_c)
    rms_c = (p_sc * math.sqrt(sum((p / p_sc) ** 2 for p in pnorms_c) / 4.0)) if p_sc > 0.0 else 0.0
    p_hat: list[Optional[np.ndarray]] = [
        (R_clean[:4, j] / pnorms_c[j]) if (pmask[j] and pnorms_c[j] > 1e-12) else None
        for j in range(4)
    ]
    gmat_c: list[list[Optional[float]]] = [
        [
            float(np.dot(p_hat[j], p_hat[k])) if (p_hat[j] is not None and p_hat[k] is not None) else None
            for k in range(4)
        ]
        for j in range(4)
    ]

    def _cos_from_unit_witness(W: Sequence[Optional[Sequence[float]]]) -> list[list[Optional[float]]]:
        out: list[list[Optional[float]]] = [[None] * 4 for _ in range(4)]
        for i in range(4):
            wi = W[i]
            if wi is None or not emask[i]:
                continue
            wv = np.asarray(wi, dtype=np.float64)
            wn = _safe_norm(wv)
            wu = wv / wn
            for j in range(4):
                if p_hat[j] is not None:
                    out[i][j] = float(np.dot(wu[:4], p_hat[j]))
        return out

    W_clean_c: list[Optional[list[float]]] = [
        _clean_unit_5d_from_col(R_clean[:, 4 + i]) if (emask[i] and enorms_c[i] > 1e-12) else None
        for i in range(4)
    ]
    cmat_c = _cos_from_unit_witness(W_clean_c)
    rel_cmat_c = _cos_from_unit_witness(W_rel)
    fix_cmat_c = _cos_from_unit_witness(W_fix)
    clean_acc_c = _strict_winner_acc(cmat_c, pmask, emask)
    rel_acc_c = _strict_winner_acc(rel_cmat_c, pmask, emask)
    fix_acc_c = _strict_winner_acc(fix_cmat_c, pmask, emask)

    complete_cov = bool(all(pmask) and all(emask))
    if complete_cov:
        wc_c = float(np.mean([float(cmat_c[i][i]) for i in range(4)]))
        bc_c = float(np.mean([float(cmat_c[i][j]) for i in range(4) for j in range(4) if i != j]))
        cm_c = wc_c - bc_c
        # Cancellation-safe relative-difference centering directly in R^8 (R11-P1-3, R12-P1-2, R12-P1-4)!
        d1_0 = [R_clean[:, j] - R_clean[:, 0] for j in range(4)]
        d2_0 = [R_clean[:, 4 + i] - R_clean[:, 4] for i in range(4)]
        dm2 = (d2_0[1] + d2_0[2] + d2_0[3]) / 4.0
        c2 = [d - dm2 for d in d2_0]
        if all(not bool(np.any(d)) for d in d1_0):
            # Identical prototypes => exact mathematical 0.0 centered separation (R12-P1-4)!
            cw_c = float(np.mean([_safe_norm(c2[i]) for i in range(4)]))
            cb_c = cw_c
            cnet_c = 0.0
            fisher_c = 1.0
        elif all(not bool(np.any(d)) for d in d2_0):
            # Identical evaluations => exact mathematical 0.0 centered separation (symmetric dual of R12-P1-4)!
            dm1 = (d1_0[1] + d1_0[2] + d1_0[3]) / 4.0
            c1 = [d - dm1 for d in d1_0]
            cw_c = float(np.mean([_safe_norm(c1[j]) for j in range(4)]))
            cb_c = cw_c
            cnet_c = 0.0
            fisher_c = 1.0
        else:
            dm1 = (d1_0[1] + d1_0[2] + d1_0[3]) / 4.0
            c1 = [d - dm1 for d in d1_0]
            w_d = [R_clean[:, 4 + i] - R_clean[:, i] for i in range(4)]
            dw_0 = [w - w_d[0] for w in w_d]
            dw_m = (dw_0[1] + dw_0[2] + dw_0[3]) / 4.0
            cd_w_vals = [_safe_norm(d - dw_m) for d in dw_0]
            cd_b_vals = [_safe_norm(c2[i] - c1[j]) for i in range(4) for j in range(4) if i != j]
            cw_c = float(np.mean(cd_w_vals))
            cb_c = float(np.mean(cd_b_vals))
            cnet_c = cb_c - cw_c
            fisher_c = (cb_c / max(cw_c, 1e-12)) if (cb_c > 0.0 or cw_c > 0.0) else 1.0
    else:
        wc_c, bc_c, cm_c, cw_c, cb_c, cnet_c, fisher_c = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0

    return {
        "G8_c": G8,
        "pnorms_c": pnorms_c,
        "enorms_c": enorms_c,
        "rms_c": rms_c,
        "gmat_c": gmat_c,
        "cmat_c": cmat_c,
        "rel_cmat_c": rel_cmat_c,
        "fix_cmat_c": fix_cmat_c,
        "clean_acc_c": clean_acc_c,
        "rel_acc_c": rel_acc_c,
        "fix_acc_c": fix_acc_c,
        "wc_c": wc_c,
        "bc_c": bc_c,
        "cm_c": cm_c,
        "cw_c": cw_c,
        "cb_c": cb_c,
        "cnet_c": cnet_c,
        "fisher_c": fisher_c,
    }


def _score_order_pair(
    r1a: np.ndarray,
    r1b: np.ndarray,
    r2a: np.ndarray,
    r2b: np.ndarray,
    *,
    valid_flags: Sequence[bool] = (True, True, True, True),
) -> dict[str, Any]:
    R_ord = _build_order_euclidean_witness(r1a, r1b, r2a, r2b)
    canon = _canonical_order_metrics_from_witness(R_ord, valid_flags)
    # Independent cancellation-safe ambient verification of signed projections (R14-P0-1)!
    c0 = r1a.reshape(-1).astype(np.float64, copy=False)
    c1 = r1b.reshape(-1).astype(np.float64, copy=False)
    D_amb = c0 - c1
    dn_amb = _safe_norm(D_amb)
    if dn_amb > 0.0 and math.isfinite(dn_amb):
        q0_amb = D_amb / dn_amb
        M_amb = 0.5 * c0 + 0.5 * c1
        m_norm = _safe_norm(M_amb)
        m_par_amb = float(np.dot(q0_amb, M_amb))
        for key_s, raw_v in (("s_ab2", r2a), ("s_ba2", r2b)):
            cv = raw_v.reshape(-1).astype(np.float64, copy=False)
            cv_norm = _safe_norm(cv)
            if cv_norm < 0.25 * m_norm:
                s_amb = float(np.dot(q0_amb, cv)) - m_par_amb
            else:
                s_amb = float(np.dot(q0_amb, cv - M_amb))
            tol_amb = max(1e-14, 1e-12 * (cv_norm + m_norm))
            _check(
                abs(float(canon[key_s]) - s_amb) <= tol_amb,
                f"Order witness {key_s} ({canon[key_s]}) drifted from ambient projection ({s_amb})",
            )
    return {
        "blind_sep": canon["blind_sep"],
        "heldout_decision_vec": canon["heldout_decision_vec"],
        "diff_norm": canon["diff_norm"],
        "scale_ref": canon["scale_ref"],
        "rep_noise_norm": canon["rep_noise_norm"],
        "replicable_order_margin": canon["replicable_order_margin"],
        "scale_inv_order_margin": canon["scale_inv_order_margin"],
        "blind_snr": canon["blind_snr"],
        "s_ab2": canon["s_ab2"],
        "s_ba2": canon["s_ba2"],
        "raw_norms_sq": canon["raw_norms_sq"],
        "order_diff_gram_4x4": canon["order_diff_gram_4x4"],
        "order_coord_witness_4x4": [[float(R_ord[a, b]) for b in range(4)] for a in range(4)],
    }


def _pack_gate_obs(r: Any) -> dict[str, Any]:
    """Serialize complete physical gate determinants so EVERY gate Boolean is reconstructable (R5-P0-1)."""
    return {
        "onset_valid": bool(r.onset_raw_token.valid),
        "current_power": float(r.current_power),
        "noise_power": float(r.noise_power),
        "power_noise_ratio": float(r.power_noise_ratio),
        "transient_mass": float(r.transient_mass),
        "cue_current_power": float(r.cue_current_power),
        "cue_noise_power": float(r.cue_noise_power),
        "cue_power_noise_ratio": float(r.cue_power_noise_ratio),
        "cue_transient_mass": float(r.cue_transient_mass),
        "cue_exposure_mass": float(r.cue_exposure_mass),
        "matrix_gate_open": bool(r.matrix_gate_open),
        "cue_power_gate_open": bool(r.cue_power_gate_open),
        "cue_response_gate_open": bool(r.cue_response_gate_open),
    }


def _onset_stats_record(
    readouts: Sequence[Any],
    q_true: np.ndarray,
    lean_ref_audits: Optional[Sequence[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Preserve None honestly AND retain per-probe validity + raw cosines for exact verification."""
    n_tot = len(readouts)
    probe_valid = [bool(r.onset_raw_token.valid) for r in readouts]
    n_valid = sum(int(v) for v in probe_valid)
    n_cv = sum(1 for r in readouts if r.onset_raw_token.cross_validated_multiview)
    raw_cos = [float(np.dot(r.onset_raw_token.u_recovered, q_true)) for r in readouts if r.onset_raw_token.valid]
    fit_res = [
        float(r.onset_raw_token.max_fitted_plane_ratio_residual)
        for r in readouts
        if r.onset_raw_token.max_fitted_plane_ratio_residual is not None
    ]
    ho_errs = [
        float(r.onset_raw_token.heldout_third_site_max_err)
        for r in readouts
        if r.onset_raw_token.heldout_third_site_max_err is not None
    ]
    abstain_reasons: dict[str, int] = {}
    for r in readouts:
        ar = str(r.onset_raw_token.abstain_reason)
        abstain_reasons[ar] = abstain_reasons.get(ar, 0) + 1

    rec: dict[str, Any] = {
        "n_total": n_tot,
        "n_valid": n_valid,
        "n_multiview_cv": n_cv,
        "probe_onset_valid": probe_valid,
        "raw_cos_values": raw_cos,
        "median_raw_cos": float(np.median(raw_cos)) if raw_cos else None,
        "max_fitted_plane_ratio_residual": float(max(fit_res)) if fit_res else None,
        "max_heldout_third_site_err": float(max(ho_errs)) if ho_errs else None,
        "total_step_caps": sum(int(r.step_cap_activations) for r in readouts),
        "abstain_reasons": abstain_reasons,
    }
    if lean_ref_audits is not None:
        rb = [float(a["max_lean_reference_bound"]) for a in lean_ref_audits if a.get("max_lean_reference_bound") is not None]
        ae = [float(a["max_actual_coeff_err"]) for a in lean_ref_audits if a.get("max_actual_coeff_err") is not None]
        rec["max_lean_reference_bound"] = float(max(rb)) if rb else None
        rec["max_actual_coeff_err"] = float(max(ae)) if ae else None
        rec["all_pairs_satisfy_lean_bound"] = bool(
            lean_ref_audits and all(bool(a.get("all_pairs_satisfy_lean_bound", False)) for a in lean_ref_audits)
        )
    return rec


def _make_matched_noise_like(
    template: np.ndarray,
    *,
    target_frob_rms: float,
    rng: np.random.Generator,
    is_skew_matrix: bool,
) -> np.ndarray:
    if target_frob_rms <= 0.0:
        return np.zeros_like(template)
    e = rng.standard_normal(template.shape)
    if is_skew_matrix:
        e = 0.5 * (e - e.T)
        d = template.shape[0]
        dof = float(d * (d - 1)) * 0.5
        return e * (target_frob_rms / math.sqrt(max(dof, 1.0)))
    dof = float(template.size)
    return e * (target_frob_rms / math.sqrt(max(dof, 1.0)))


def _score_4way_donor_unified(
    reps_1: Sequence[np.ndarray],
    reps_2: Sequence[np.ndarray],
    *,
    rel_noise_std: float,
    abs_noise_frob: float,
    rng_rel: np.random.Generator,
    rng_abs: np.random.Generator,
    is_skew_matrix: bool,
    valid_1: Optional[Sequence[bool]] = None,
    valid_2: Optional[Sequence[bool]] = None,
) -> dict[str, Any]:
    """
    Exploit-Proof Unified Cosine Donor Classifier (R3-P1-1 & R3-P1-2 remediated!):
      - `centered_net_donor_separation` subtracts each replicate's 4-donor mean BEFORE computing
        `mean(d_between) - mean(d_within)` (Frobenius units), achieving EXACT invariance to ANY
        common additive replicate translation `R2[i] -> R2[i] + Delta`!
      - Tracks `n_prototype_failures`, `n_abstentions`, and `complete_coverage` separately.
      - Whenever `not complete_coverage` (ANY invalid/zero prototype OR evaluation), sets
        `centered_net_donor_separation = 0.0` and `cosine_margin = 0.0` so missing representations
        can NEVER generate favorable separation or margin evidence!
      - Relative noise uses exact RMS norm `sqrt(mean(||R_i||_F^2))`.
    """
    v1 = [True] * 4 if valid_1 is None else [bool(x) for x in valid_1]
    v2 = [True] * 4 if valid_2 is None else [bool(x) for x in valid_2]
    # Purely per-vector ambient validity masks (100% permutation-invariant — R13-P1-3)!
    proto_ok = [bool(v1[j] and _safe_norm(reps_1[j].reshape(-1)) > 1e-12) for j in range(4)]
    eval_ok = [bool(v2[i] and _safe_norm(reps_2[i].reshape(-1)) > 1e-12) for i in range(4)]
    n_valid_protos = sum(int(x) for x in proto_ok)
    n_proto_fails = 4 - n_valid_protos
    n_valid_evals = sum(int(x) for x in eval_ok)
    n_abstentions = 4 - n_valid_evals
    complete_cov = bool(n_proto_fails == 0 and n_abstentions == 0)

    raw_pnorms = [_safe_norm(r.reshape(-1)) if proto_ok[j] else 0.0 for j, r in enumerate(reps_1)]
    raw_psc = max(raw_pnorms)
    rms_norm = (raw_psc * math.sqrt(sum((p / raw_psc) ** 2 for p in raw_pnorms) / 4.0)) if raw_psc > 0.0 else 0.0

    def _noisy_eval_mats(target_frob: float, rng_u: Optional[np.random.Generator]) -> list[np.ndarray]:
        mats: list[np.ndarray] = []
        for i in range(4):
            if (target_frob <= 0.0) or (rng_u is None) or (not eval_ok[i]):
                mats.append(reps_2[i] if eval_ok[i] else np.zeros_like(reps_2[i]))
            else:
                mats.append(
                    reps_2[i] + _make_matched_noise_like(
                        reps_2[i], target_frob_rms=target_frob, rng=rng_u, is_skew_matrix=is_skew_matrix
                    )
                )
        return mats

    zero_mats = _noisy_eval_mats(0.0, rng_rel)
    rel_mats = _noisy_eval_mats(rel_noise_std * rms_norm, rng_rel)
    fix_mats = _noisy_eval_mats(abs_noise_frob, rng_abs)

    # Construct exact 2-stage QR Euclidean donor witness & delegate ALL 18 derived fields to shared canonical helper!
    R_clean, W_rel, W_fix = _build_donor_euclidean_witness(reps_1, reps_2, proto_ok, eval_ok, rel_mats, fix_mats)
    _, W_zero, _ = _build_donor_euclidean_witness(reps_1, reps_2, proto_ok, eval_ok, zero_mats, zero_mats)
    canon_d = _canonical_donor_metrics_from_witness(R_clean, W_rel, W_fix, proto_ok, eval_ok)
    zero_d = _canonical_donor_metrics_from_witness(R_clean, W_zero, W_zero, proto_ok, eval_ok)
    _check(
        _strict_exact_equal(canon_d["cmat_c"], zero_d["rel_cmat_c"]) and canon_d["clean_acc_c"] == zero_d["rel_acc_c"],
        "Unified classifier violated zero-noise identity!",
    )
    # Meaningful independent ambient direct-cosine verification (R13-P1-2, overflow-safe scaled unit dots)!
    for i in range(4):
        if not eval_ok[i]:
            continue
        vi = reps_2[i].reshape(-1).astype(np.float64, copy=False)
        ui = vi / _safe_norm(vi)
        for j in range(4):
            if not proto_ok[j]:
                continue
            pj = reps_1[j].reshape(-1).astype(np.float64, copy=False)
            upj = pj / _safe_norm(pj)
            cos_amb = float(np.dot(ui, upj))
            cos_wit = float(canon_d["cmat_c"][i][j])
            _check(abs(cos_amb - cos_wit) <= 1e-13, f"Witness cosine ({cos_wit}) drifted from ambient ({cos_amb}) at ({i},{j})")

    return {
        "clean_acc": float(canon_d["clean_acc_c"]),
        "rel_noisy_acc": float(canon_d["rel_acc_c"]),
        "fixed_noisy_acc": float(canon_d["fix_acc_c"]),
        "within_cos": float(canon_d["wc_c"]),
        "between_cos": float(canon_d["bc_c"]),
        "cosine_margin": float(canon_d["cm_c"]),
        "centered_within_sep_norm": float(canon_d["cw_c"]),
        "centered_between_sep_norm": float(canon_d["cb_c"]),
        "centered_net_donor_separation": float(canon_d["cnet_c"]),
        "rms_rep_norm": float(canon_d["rms_c"]),
        "fisher_snr": float(canon_d["fisher_c"]),
        "proto_valid_mask": [bool(x) for x in proto_ok],
        "eval_valid_mask": [bool(x) for x in eval_ok],
        "proto_norms": canon_d["pnorms_c"],
        "eval_norms": canon_d["enorms_c"],
        "proto_gram_cos": canon_d["gmat_c"],
        "clean_cos_matrix": canon_d["cmat_c"],
        "rel_noisy_cos_matrix": canon_d["rel_cmat_c"],
        "fixed_noisy_cos_matrix": canon_d["fix_cmat_c"],
        "donor_gram_8x8": canon_d["G8_c"],
        "donor_coord_witness_8x8": [[float(R_clean[a, b]) for b in range(8)] for a in range(8)],
        "rel_noisy_unit_witness_4x5": W_rel,
        "fixed_noisy_unit_witness_4x5": W_fix,
        "n_valid_prototypes": int(n_valid_protos),
        "n_prototype_failures": int(n_proto_fails),
        "n_valid_evals": int(n_valid_evals),
        "n_abstentions": int(n_abstentions),
        "complete_coverage": complete_cov,
    }


# ---------------------------------------------------------------------------
# Shared Pure Reconstruction Helpers (Used by BOTH Runners & Verdict Engine!)
# ---------------------------------------------------------------------------


def _aggregate_f1_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for arm in sorted(rows[0]["arms"].keys()):
        sub = [r["arms"][arm] for r in rows]
        out: dict[str, Any] = {
            "n_worlds": len(sub),
            "blind_sep_count": sum(
                1
                for x in sub
                if (float(x["diff_norm"]) > 1e-9 and x["heldout_decision_vec"] == [1, -1])
            ),
            "median_diff_norm": float(np.median([x["diff_norm"] for x in sub])),
            "median_replicable_margin": float(np.median([x["replicable_order_margin"] for x in sub])),
            "median_scale_inv_margin": float(np.median([x["scale_inv_order_margin"] for x in sub])),
            "median_blind_snr": float(np.median([x["blind_snr"] for x in sub])),
        }
        if "matrix_gate_ab" in sub[0]:
            out["matrix_gate_individual_count"] = sum(int(x["matrix_gate_ab"]) + int(x["matrix_gate_ba"]) for x in sub)
            out["cue_response_gate_individual_count"] = sum(int(x["cue_response_gate_ab"]) + int(x["cue_response_gate_ba"]) for x in sub)
            out["cue_power_gate_individual_count"] = sum(int(x["cue_power_gate_ab"]) + int(x["cue_power_gate_ba"]) for x in sub)
            out["gate_individual_total"] = 2 * len(sub)
            out["median_mass"] = float(np.median([0.5 * (x["mass_ab"] + x["mass_ba"]) for x in sub]))
            out["median_power_ratio"] = float(np.median([x["ratio_ab"] for x in sub]))
            out["median_cue_ratio"] = float(np.median([x["cue_ratio_ab"] for x in sub]))
            out["median_cue_exposure"] = float(np.median([x["cue_exposure_ab"] for x in sub]))
            out["onset_total_probes"] = sum(int(x["onset"]["n_total"]) for x in sub)
            out["onset_valid_probes"] = sum(int(x["onset"]["n_valid"]) for x in sub)
            out["onset_multiview_cv_probes"] = sum(int(x["onset"]["n_multiview_cv"]) for x in sub)
            out["total_step_caps_all_probes"] = sum(int(x["onset"]["total_step_caps"]) for x in sub)
            # True pooled median across ALL valid probes (R3-P0-1)!
            pooled_cos = [float(v) for x in sub for v in x["onset"].get("raw_cos_values", [])]
            fit_vals = [x["onset"]["max_fitted_plane_ratio_residual"] for x in sub if x["onset"]["max_fitted_plane_ratio_residual"] is not None]
            ho_vals = [x["onset"]["max_heldout_third_site_err"] for x in sub if x["onset"]["max_heldout_third_site_err"] is not None]
            out["pooled_median_raw_cos"] = float(np.median(pooled_cos)) if pooled_cos else None
            out["max_fitted_plane_ratio_residual"] = float(max(fit_vals)) if fit_vals else None
            out["max_heldout_third_site_err"] = float(max(ho_vals)) if ho_vals else None
            if "max_lean_reference_bound" in sub[0]["onset"]:
                rb_vals = [x["onset"]["max_lean_reference_bound"] for x in sub if x["onset"]["max_lean_reference_bound"] is not None]
                ae_vals = [x["onset"]["max_actual_coeff_err"] for x in sub if x["onset"]["max_actual_coeff_err"] is not None]
                out["max_lean_reference_bound"] = float(max(rb_vals)) if rb_vals else None
                out["max_actual_coeff_err"] = float(max(ae_vals)) if ae_vals else None
                out["all_pairs_satisfy_lean_bound"] = bool(all(bool(x["onset"].get("all_pairs_satisfy_lean_bound", False)) for x in sub))
        if "cold_matrix_gate" in sub[0]:
            out["false_cold_matrix"] = sum(int(x["cold_matrix_gate"]) for x in sub)
            out["false_cold_cue_response"] = sum(int(x["cold_cue_response_gate"]) for x in sub)
            out["false_unseen_matrix"] = sum(int(x["unseen_matrix_gate"]) for x in sub)
            out["false_unseen_cue_response"] = sum(int(x["unseen_cue_response_gate"]) for x in sub)
            out["false_ood_matrix"] = sum(int(x["ood_matrix_gate"]) for x in sub)
            out["false_ood_cue_response"] = sum(int(x["ood_cue_response_gate"]) for x in sub)
            out["median_z_gap"] = float(np.median([x["z_gap"] for x in sub]))
        summary[arm] = out
    return summary


def _compute_f1_blocks(rows_01: Sequence[dict[str, Any]], rows_005: Sequence[dict[str, Any]]) -> dict[str, int]:
    if len(rows_01) < 24 or len(rows_005) < 24:
        return {}
    def _is_sep(row: dict[str, Any]) -> bool:
        a = row["arms"]["living_frontier_ro"]
        return bool(float(a["diff_norm"]) > 1e-9 and a["heldout_decision_vec"] == [1, -1])
    return {
        "block1_dt01_living_sep": sum(1 for r in rows_01[:12] if _is_sep(r)),
        "block2_dt01_living_sep": sum(1 for r in rows_01[12:24] if _is_sep(r)),
        "block1_dt005_living_sep": sum(1 for r in rows_005[:12] if _is_sep(r)),
        "block2_dt005_living_sep": sum(1 for r in rows_005[12:24] if _is_sep(r)),
    }


def _compute_f1_heldout_flips(rows_01: Sequence[dict[str, Any]], rows_005: Sequence[dict[str, Any]]) -> int:
    """Pure per-trial held-out decision flips across dt=0.1 vs dt=0.05 (R3-P2-1: separate from train reversal!)."""
    flips = 0
    for r01, r005 in zip(rows_01, rows_005):
        dv01 = r01["arms"]["living_frontier_ro"]["heldout_decision_vec"]
        dv005 = r005["arms"]["living_frontier_ro"]["heldout_decision_vec"]
        if int(dv01[0]) != int(dv005[0]):
            flips += 1
        if int(dv01[1]) != int(dv005[1]):
            flips += 1
    return flips


def _compute_f1_contrasts(rows_01: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    def _pw(arm_a: str, arm_b: str, key: str) -> dict[str, Any]:
        return _paired_wilcoxon_signed_rank(
            [r["arms"][arm_a][key] for r in rows_01],
            [r["arms"][arm_b][key] for r in rows_01],
        )

    return _apply_holm_family(
        {
            "frontier_vs_froz_dorm_diff": _pw("living_frontier_ro", "frozen_dormant_K", "diff_norm"),
            "frontier_vs_froz_norm_diff": _pw("living_frontier_ro", "frozen_norm_matched_K", "diff_norm"),
            "frontier_vs_froz_chiral_diff": _pw("living_frontier_ro", "frozen_sym_chiral", "diff_norm"),
            "frontier_vs_froz_norm_scmargin": _pw("living_frontier_ro", "frozen_norm_matched_K", "scale_inv_order_margin"),
            "frontier_vs_perm_chance_scmargin": _pw("living_frontier_ro", "permuted_chance_null", "scale_inv_order_margin"),
            "frontier_vs_perm_chance_snr": _pw("living_frontier_ro", "permuted_chance_null", "blind_snr"),
            "frontier_vs_static_gram_scmargin": _pw("living_frontier_ro", "static_gram_ZZt", "scale_inv_order_margin"),
            "frontier_vs_static_pull_scmargin": _pw("living_frontier_ro", "static_pull_q", "scale_inv_order_margin"),
            "transKA_vs_froz_norm_diff": _pw("trans_KA_only", "frozen_norm_matched_K", "diff_norm"),
            "transKA_vs_trace_only_diff": _pw("trans_KA_only", "trans_trace_only", "diff_norm"),
            "frontier_vs_flat_matched_diff": _pw("living_frontier_ro", "living_flat_matched_ro", "diff_norm"),
        },
        alpha=0.01,
    )


def _aggregate_f2_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for arm in sorted(rows[0]["arms"].keys()):
        sub = [r["arms"][arm] for r in rows]
        summary[arm] = {
            "n_worlds": len(sub),
            "mean_clean_acc": float(np.mean([x["clean_acc"] for x in sub])),
            "mean_rel_noisy_acc": float(np.mean([x["rel_noisy_acc"] for x in sub])),
            "mean_fixed_noisy_acc": float(np.mean([x["fixed_noisy_acc"] for x in sub])),
            "median_cosine_margin": float(np.median([x["cosine_margin"] for x in sub])),
            "mean_cosine_margin": float(np.mean([x["cosine_margin"] for x in sub])),
            "median_centered_net_donor_separation": float(np.median([x["centered_net_donor_separation"] for x in sub])),
            "median_fisher_snr": float(np.median([x["fisher_snr"] for x in sub])),
            "total_abstentions": sum(int(x["n_abstentions"]) for x in sub),
            "total_prototype_failures": sum(int(x["n_prototype_failures"]) for x in sub),
            "total_valid_evals": sum(int(x["n_valid_evals"]) for x in sub),
        }
    return summary


def _compute_f2_contrasts(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    def _pw(arm_a: str, arm_b: str, key: str) -> dict[str, Any]:
        return _paired_wilcoxon_signed_rank(
            [r["arms"][arm_a][key] for r in rows],
            [r["arms"][arm_b][key] for r in rows],
        )

    return _apply_holm_family(
        {
            "frontier_vs_froz_dorm_margin": _pw("living_frontier_ro", "frozen_dormant_K", "cosine_margin"),
            "frontier_vs_froz_norm_margin": _pw("living_frontier_ro", "frozen_norm_matched_K", "cosine_margin"),
            "frontier_vs_perm_null_margin": _pw("living_frontier_ro", "permuted_donor_chance_null", "cosine_margin"),
            "frontier_vs_reassigned_margin": _pw("living_frontier_ro", "donor_reassigned_null", "cosine_margin"),
            "frontier_vs_static_fullZ_margin": _pw("living_frontier_ro", "static_full_Z", "cosine_margin"),
            "frontier_vs_static_gram_margin": _pw("living_frontier_ro", "static_gram_ZZt", "cosine_margin"),
            "frontier_vs_froz_chiral_fixed_noisy_acc": _pw("living_frontier_ro", "frozen_sym_chiral", "fixed_noisy_acc"),
            "transKA_vs_froz_norm_margin": _pw("trans_KA_only", "frozen_norm_matched_K", "cosine_margin"),
            "transKA_vs_static_gram_margin": _pw("trans_KA_only", "static_gram_ZZt", "cosine_margin"),
            "symCLR_vs_froz_norm_margin": _pw("dyn_sym_clr_only", "frozen_norm_matched_K", "cosine_margin"),
            "frontier_vs_flat_matched_centered_net_sep": _pw("living_frontier_ro", "living_flat_matched_ro", "centered_net_donor_separation"),
        },
        alpha=0.01,
    )


def _aggregate_f3_order_summary(order_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    o_summary: dict[str, Any] = {}
    for arm in sorted(order_rows[0]["arms"].keys()):
        sub = [r["arms"][arm] for r in order_rows]
        entry: dict[str, Any] = {
            "n_scenarios": len(sub),
            "blind_sep_count": sum(
                1
                for x in sub
                if (float(x["diff_norm"]) > 1e-9 and x["heldout_decision_vec"] == [1, -1])
            ),
            "median_diff_norm": float(np.median([x["diff_norm"] for x in sub])),
            "median_scale_inv_margin": float(np.median([x["scale_inv_order_margin"] for x in sub])),
            "median_blind_snr": float(np.median([x["blind_snr"] for x in sub])),
        }
        if "matrix_gate_ab" in sub[0]:
            entry["matrix_gate_individual_count"] = sum(int(x["matrix_gate_ab"]) + int(x["matrix_gate_ba"]) for x in sub)
            entry["cue_response_gate_individual_count"] = sum(int(x["cue_response_gate_ab"]) + int(x["cue_response_gate_ba"]) for x in sub)
            entry["onset_total_probes"] = sum(int(x["onset"]["n_total"]) for x in sub)
            entry["onset_valid_probes"] = sum(int(x["onset"]["n_valid"]) for x in sub)
            entry["onset_multiview_cv_probes"] = sum(int(x["onset"]["n_multiview_cv"]) for x in sub)
            pooled_cos = [float(v) for x in sub for v in x["onset"].get("raw_cos_values", [])]
            entry["pooled_median_raw_cos"] = float(np.median(pooled_cos)) if pooled_cos else None
            if "max_lean_reference_bound" in sub[0]["onset"]:
                rb_v = [x["onset"]["max_lean_reference_bound"] for x in sub if x["onset"]["max_lean_reference_bound"] is not None]
                entry["max_lean_reference_bound"] = float(max(rb_v)) if rb_v else None
                entry["all_pairs_satisfy_lean_bound"] = bool(all(bool(x["onset"].get("all_pairs_satisfy_lean_bound", False)) for x in sub))
        if "cold_matrix_gate" in sub[0]:
            entry["false_cold_matrix"] = sum(int(x["cold_matrix_gate"]) for x in sub)
            entry["false_cold_cue_response"] = sum(int(x["cold_cue_response_gate"]) for x in sub)
            entry["false_unseen_oov_matrix"] = sum(int(x["unseen_matrix_gate"]) for x in sub)
            entry["false_unseen_oov_cue_response"] = sum(int(x["unseen_cue_response_gate"]) for x in sub)
            entry["max_unseen_oov_phi_burg"] = float(max(x["unseen_phi_burg"] for x in sub))
        o_summary[arm] = entry
    return o_summary


def _aggregate_f3_donor_summary(donor_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    d_summary: dict[str, Any] = {}
    for arm in sorted(donor_rows[0]["arms"].keys()):
        sub = [r["arms"][arm] for r in donor_rows]
        d_summary[arm] = {
            "n_scenarios": len(sub),
            "mean_clean_acc": float(np.mean([x["clean_acc"] for x in sub])),
            "mean_rel_noisy_acc": float(np.mean([x["rel_noisy_acc"] for x in sub])),
            "mean_fixed_noisy_acc": float(np.mean([x["fixed_noisy_acc"] for x in sub])),
            "median_cosine_margin": float(np.median([x["cosine_margin"] for x in sub])),
            "median_centered_net_donor_separation": float(np.median([x["centered_net_donor_separation"] for x in sub])),
            "median_fisher_snr": float(np.median([x["fisher_snr"] for x in sub])),
            "total_abstentions": sum(int(x["n_abstentions"]) for x in sub),
            "total_prototype_failures": sum(int(x["n_prototype_failures"]) for x in sub),
            "total_valid_evals": sum(int(x["n_valid_evals"]) for x in sub),
        }
    return d_summary


def _compute_f3_contrasts(
    order_rows: Sequence[dict[str, Any]], donor_rows: Sequence[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    def _pwo(arm_a: str, arm_b: str, key: str) -> dict[str, Any]:
        return _paired_wilcoxon_signed_rank(
            [r["arms"][arm_a][key] for r in order_rows],
            [r["arms"][arm_b][key] for r in order_rows],
        )

    def _pwd(arm_a: str, arm_b: str, key: str) -> dict[str, Any]:
        return _paired_wilcoxon_signed_rank(
            [r["arms"][arm_a][key] for r in donor_rows],
            [r["arms"][arm_b][key] for r in donor_rows],
        )

    return _apply_holm_family(
        {
            "prose_ord_frontier_vs_froz_norm_diff": _pwo("living_frontier_ro", "frozen_norm_matched_K", "diff_norm"),
            "prose_ord_frontier_vs_perm_scmargin": _pwo("living_frontier_ro", "permuted_chance_null", "scale_inv_order_margin"),
            "prose_donor_frontier_vs_froz_norm_margin": _pwd("living_frontier_ro", "frozen_norm_matched_K", "cosine_margin"),
            "prose_donor_frontier_vs_perm_margin": _pwd("living_frontier_ro", "permuted_donor_chance_null", "cosine_margin"),
            "prose_donor_frontier_vs_static_fullZ_margin": _pwd("living_frontier_ro", "static_full_Z", "cosine_margin"),
            "prose_donor_frontier_vs_static_gram_margin": _pwd("living_frontier_ro", "static_gram_ZZt", "cosine_margin"),
            "prose_donor_frontier_vs_flat_matched_centered_net_sep": _pwd("living_frontier_ro", "living_flat_matched_ro", "centered_net_donor_separation"),
        },
        alpha=0.01,
    )


# ---------------------------------------------------------------------------
# Family 1: Opposite-Order, Isolated Transplants & Complete 2-Res Audit
# ---------------------------------------------------------------------------


def run_family1(seeds: Sequence[int]) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg_live = LivingSensorConfig()
    cfg_no_meta = LivingSensorConfig(use_meta_alignment=False)
    cfg_gm_ext = LivingSensorConfig(coupling_norm_mode="gain_matched_extensive", chiral_norm_mode="gain_matched_extensive")
    cfg_sym_only = LivingSensorConfig(living_k=True, living_a=False)
    cfg_canon_knuc0 = LivingSensorConfig(k_nuc=0.0)
    cfg_froz_dorm = LivingSensorConfig(living_k=False, living_a=False)
    cfg_froz_chiral = LivingSensorConfig(living_k=False, living_a=True)

    rows_01: list[dict[str, Any]] = []
    rows_005: list[dict[str, Any]] = []
    cond_cov_dt01_ref: list[float] = []
    cond_cov_dt01_rot: list[float] = []
    cond_cov_dt005_ref: list[float] = []
    cond_cov_dt005_rot: list[float] = []
    indep_birth_stats: dict[str, dict[str, list[float]]] = {
        "reflection_det_neg1": {"res": [], "gram": [], "coord": [], "procrustes": [], "biv": []},
        "proper_rotation_det_pos1": {"res": [], "gram": [], "coord": [], "procrustes": [], "biv": []},
    }
    res_train_contrast_reversals = 0
    res_k_drifts: list[float] = []
    res_a_drifts: list[float] = []
    res_t_cosines: list[float] = []
    res_t_amp_drifts: list[float] = []
    birth_max_tangents: list[float] = []
    max_telescoping_err = 0.0
    max_p_hist_comm_gap = 0.0
    max_trans_z_gap = 0.0
    max_null_diff = 0.0
    noise_stress_rows: dict[str, list[dict[str, Any]]] = {s: [] for s in ("0.0", "1e-8", "1e-5", "1e-3")}

    for seed in seeds:
        Z0, K0, X_init, rng, birth_tang = _make_birth_world(seed, N=24, D=12)
        birth_max_tangents.append(birth_tang)
        D = Z0.shape[1]
        Q_orth, _ = np.linalg.qr(rng.standard_normal((D, 7)))
        mu_A, mu_B, mu_C, mu_unseen = Q_orth[:, 0], Q_orth[:, 1], Q_orth[:, 2], Q_orth[:, 3]
        sub3 = Q_orth[:, :3]

        def _j3(mu: np.ndarray, sc: float) -> np.ndarray:
            return _unit_vec(mu + sc * (sub3 @ rng.standard_normal(3)))

        seq_A1 = [_j3(mu_A, 0.12) for _ in range(6)]
        seq_B1 = [_j3(mu_B, 0.12) for _ in range(6)]
        seq_C1 = [_j3(mu_C, 0.08) for _ in range(4)]
        seq_A2 = [_j3(mu_A, 0.12) for _ in range(6)]
        seq_B2 = [_j3(mu_B, 0.12) for _ in range(6)]
        seq_C2 = [_j3(mu_C, 0.08) for _ in range(4)]
        q_probe = _unit_vec(0.50 * mu_A + 0.50 * mu_B + 0.45 * mu_C)
        q_unseen = mu_unseen.copy()
        q_rand_ood = _unit_vec(rng.standard_normal(D))

        bag1 = seq_A1 + seq_B1
        bag2 = seq_A2 + seq_B2
        idx_p1a = _sattolo_derangement(list(range(len(bag1))), rng)
        idx_p1b = _sattolo_derangement(list(range(len(bag1))), rng)
        idx_p2a = _sattolo_derangement(list(range(len(bag2))), rng)
        idx_p2b = _sattolo_derangement(list(range(len(bag2))), rng)
        perm_chance_1a = [bag1[i] for i in idx_p1a]
        perm_chance_1b = [bag1[i] for i in idx_p1b]
        perm_chance_2a = [bag2[i] for i in idx_p2a]
        perm_chance_2b = [bag2[i] for i in idx_p2b]
        perm_shared_2a = [bag2[i] for i in idx_p1a]
        perm_shared_2b = [bag2[i] for i in idx_p1b]

        def _evolve(
            cfg: LivingSensorConfig,
            z_init: np.ndarray,
            k_init: np.ndarray,
            hist: Sequence[np.ndarray],
            br: Sequence[np.ndarray],
            dt: float,
        ) -> LivingZeroNNPerturbationSensor:
            m = LivingZeroNNPerturbationSensor(z_init, k_init, config=cfg)
            n_sub = int(round(0.6 / dt))
            m.stream_sequence(hist, steps_per_item=n_sub, dt=dt)
            m.stream_sequence(br, steps_per_item=n_sub, dt=dt)
            return m

        def _run_resolution(dt: float) -> tuple[dict[str, Any], dict[str, Any]]:
            nonlocal max_telescoping_err, max_p_hist_comm_gap, max_trans_z_gap, max_null_diff
            n_steps = int(round(8.0 / dt))
            m_ab1 = _evolve(cfg_live, Z0, K0, seq_A1 + seq_B1, seq_C1, dt)
            m_ba1 = _evolve(cfg_live, Z0, K0, seq_B1 + seq_A1, seq_C1, dt)
            m_ab2 = _evolve(cfg_live, Z0, K0, seq_A2 + seq_B2, seq_C2, dt)
            m_ba2 = _evolve(cfg_live, Z0, K0, seq_B2 + seq_A2, seq_C2, dt)
            w_p_hist_gap = 0.0
            w_trans_z_gap = 0.0

            for ma, mb in ((m_ab1, m_ba1), (m_ab2, m_ba2)):
                max_telescoping_err = max(
                    max_telescoping_err,
                    ma.verify_sherman_morrison_telescoping(),
                    mb.verify_sherman_morrison_telescoping(),
                )
                pg = float(np.linalg.norm(ma.P_hist - mb.P_hist, ord="fro"))
                w_p_hist_gap = max(w_p_hist_gap, pg)
                max_p_hist_comm_gap = max(max_p_hist_comm_gap, pg)
                _check(pg < 1e-11, f"P_hist commutativity violation {pg:.3e}")

            P_canon_1 = 0.5 * (m_ab1.P_hist + m_ba1.P_hist)
            P_canon_2 = 0.5 * (m_ab2.P_hist + m_ba2.P_hist)

            k_target = 0.5 * (float(np.linalg.norm(m_ab1.K, "fro")) + float(np.linalg.norm(m_ba1.K, "fro")))
            K_norm_matched = K0 * (k_target / max(float(np.linalg.norm(K0, "fro")), 1e-12))
            Z_nm_eq, binfo_nm = solve_burg_anchors_pure_np(
                K_norm_matched,
                dim=D,
                alpha_burg=cfg_froz_dorm.alpha_burg,
                eps_anc_scale=cfg_froz_dorm.eps_anc_scale,
                gamma_mean=cfg_froz_dorm.gamma_mean,
                d0_norm=cfg_froz_dorm.d0_norm,
                coupling_norm_mode=cfg_froz_dorm.coupling_norm_mode,
                steps=1000,
                dt=0.25,
                tol=1e-6,
                Z_init=Z0,
            )
            _check(bool(binfo_nm["converged"]), f"Equilibrated norm-matched K failed to converge on seed={seed}")
            K_avg_living = 0.5 * (m_ab1.K + m_ba1.K)

            pr_ab1 = _probe_paired_checked(m_ab1, q_probe, dt=dt, n_steps=n_steps)
            pr_ba1 = _probe_paired_checked(m_ba1, q_probe, dt=dt, n_steps=n_steps)
            pr_ab2 = _probe_paired_checked(m_ab2, q_probe, dt=dt, n_steps=n_steps)
            pr_ba2 = _probe_paired_checked(m_ba2, q_probe, dt=dt, n_steps=n_steps)
            lean_audits = [ms.verify_onset_lean_reference_bound(q_probe, dt=dt) for ms in (m_ab1, m_ba1, m_ab2, m_ba2)]

            w_arms: dict[str, Any] = {}

            def _pack_arm(
                rs: Sequence[Any],
                extra: Optional[dict[str, Any]] = None,
                ref_audits: Optional[Sequence[dict[str, Any]]] = None,
            ) -> dict[str, Any]:
                v_flags = [bool(r.onset_raw_token.valid) for r in rs]
                sc = _score_order_pair(
                    rs[0].bivector_integral, rs[1].bivector_integral, rs[2].bivector_integral, rs[3].bivector_integral,
                    valid_flags=v_flags,
                )
                onset = _onset_stats_record(rs, q_probe, lean_ref_audits=ref_audits)
                g_ab = _pack_gate_obs(rs[0])
                g_ba = _pack_gate_obs(rs[1])
                rec = {
                    **sc,
                    "gate_ab": g_ab,
                    "gate_ba": g_ba,
                    "matrix_gate_ab": g_ab["matrix_gate_open"],
                    "matrix_gate_ba": g_ba["matrix_gate_open"],
                    "cue_response_gate_ab": g_ab["cue_response_gate_open"],
                    "cue_response_gate_ba": g_ba["cue_response_gate_open"],
                    "cue_power_gate_ab": g_ab["cue_power_gate_open"],
                    "cue_power_gate_ba": g_ba["cue_power_gate_open"],
                    "mass_ab": g_ab["transient_mass"],
                    "mass_ba": g_ba["transient_mass"],
                    "ratio_ab": g_ab["power_noise_ratio"],
                    "cue_ratio_ab": g_ab["cue_power_noise_ratio"],
                    "cue_exposure_ab": g_ab["cue_exposure_mass"],
                    "onset": onset,
                }
                if extra:
                    rec.update(extra)
                return rec

            cold_m = LivingZeroNNPerturbationSensor(Z0, K0, config=cfg_live)
            r_cold = _probe_checked(cold_m, q_probe, dt=dt, n_steps=n_steps)
            r_unseen = _probe_checked(m_ab1, q_unseen, dt=dt, n_steps=n_steps)
            r_ood = _probe_checked(m_ab1, q_rand_ood, dt=dt, n_steps=n_steps)
            g_cold = _pack_gate_obs(r_cold)
            g_unseen = _pack_gate_obs(r_unseen)
            g_ood = _pack_gate_obs(r_ood)

            w_arms["living_frontier_ro"] = _pack_arm(
                [pr_ab1.frontier, pr_ba1.frontier, pr_ab2.frontier, pr_ba2.frontier],
                extra={
                    "cold_gate_obs": g_cold,
                    "unseen_gate_obs": g_unseen,
                    "ood_gate_obs": g_ood,
                    "cold_matrix_gate": g_cold["matrix_gate_open"],
                    "cold_cue_response_gate": g_cold["cue_response_gate_open"],
                    "cold_mass": g_cold["transient_mass"],
                    "unseen_matrix_gate": g_unseen["matrix_gate_open"],
                    "unseen_cue_response_gate": g_unseen["cue_response_gate_open"],
                    "unseen_mass": g_unseen["transient_mass"],
                    "ood_matrix_gate": g_ood["matrix_gate_open"],
                    "ood_cue_response_gate": g_ood["cue_response_gate_open"],
                    "ood_mass": g_ood["transient_mass"],
                    "z_gap": float(np.linalg.norm(m_ab1.Z - m_ba1.Z, "fro") / math.sqrt(float(m_ab1.N))),
                },
                ref_audits=lean_audits,
            )
            w_arms["living_flat_matched_ro"] = _pack_arm(
                [pr_ab1.flat_gain_matched, pr_ba1.flat_gain_matched, pr_ab2.flat_gain_matched, pr_ba2.flat_gain_matched]
            )
            # Genuine history-preserving frozen-probe control (R3-P1-6: dK/dt == 0, dA/dt == 0 during probe ONLY!)
            rs_fp = [
                _probe_checked(_clone_frozen_probe_from_living(ms), q_probe, dt=dt, n_steps=n_steps)
                for ms in (m_ab1, m_ba1, m_ab2, m_ba2)
            ]
            w_arms["living_history_frozen_probe"] = _pack_arm(rs_fp)

            w_arms["living_cue_vec"] = _score_order_pair(
                pr_ab1.frontier.probe_tangent_vector,
                pr_ba1.frontier.probe_tangent_vector,
                pr_ab2.frontier.probe_tangent_vector,
                pr_ba2.frontier.probe_tangent_vector,
            )

            z1a, g1a = m_ab1.static_full_endpoint_state()
            z1b, g1b = m_ba1.static_full_endpoint_state()
            z2a, g2a = m_ab2.static_full_endpoint_state()
            z2b, g2b = m_ba2.static_full_endpoint_state()
            w_arms["static_full_Z"] = _score_order_pair(z1a, z1b, z2a, z2b)
            w_arms["static_gram_ZZt"] = _score_order_pair(g1a, g1b, g2a, g2b)
            w_arms["static_pull_q"] = _score_order_pair(
                m_ab1.static_endpoint_readout(q_probe),
                m_ba1.static_endpoint_readout(q_probe),
                m_ab2.static_endpoint_readout(q_probe),
                m_ba2.static_endpoint_readout(q_probe),
            )

            for tm in ("KA_only", "K_only", "A_only", "trace_only", "matched_null"):
                ms_t = []
                for ms, p_can in ((m_ab1, P_canon_1), (m_ba1, P_canon_1), (m_ab2, P_canon_2), (m_ba2, P_canon_2)):
                    t_sens, zg, pg = _make_isolated_transplant(ms, Z_ref=Z0, K_ref=K0, P_hist_canon=p_can, mode=tm)
                    w_trans_z_gap = max(w_trans_z_gap, zg)
                    w_p_hist_gap = max(w_p_hist_gap, pg)
                    max_trans_z_gap = max(max_trans_z_gap, zg)
                    max_p_hist_comm_gap = max(max_p_hist_comm_gap, pg)
                    ms_t.append(t_sens)
                rs_t = [_probe_checked(t_s, q_probe, dt=dt, n_steps=n_steps) for t_s in ms_t]
                packed = _pack_arm(rs_t)
                if tm == "matched_null":
                    max_null_diff = max(max_null_diff, float(packed["diff_norm"]))
                w_arms[f"trans_{tm}"] = packed

            ctrl_list = [
                ("frozen_dormant_K", cfg_froz_dorm, Z0, K0),
                ("frozen_norm_matched_K", cfg_froz_dorm, Z0, K_norm_matched),
                ("frozen_equil_norm_matched_K", cfg_froz_dorm, Z_nm_eq, K_norm_matched),
                ("frozen_avg_living_K_replay", cfg_froz_dorm, Z0, K_avg_living),
                ("frozen_sym_chiral", cfg_froz_chiral, Z0, K0),
                ("dyn_no_meta", cfg_no_meta, Z0, K0),
                ("dyn_gm_ext", cfg_gm_ext, Z0, K0),
                ("dyn_sym_clr_only", cfg_sym_only, Z0, K0),
                ("dyn_canonical_knuc0", cfg_canon_knuc0, Z0, K0),
            ]
            for cname, cfg_c, z_c, k_c in ctrl_list:
                rs_c = [
                    _probe_checked(_evolve(cfg_c, z_c, k_c, h, b, dt), q_probe, dt=dt, n_steps=n_steps)
                    for h, b in (
                        (seq_A1 + seq_B1, seq_C1),
                        (seq_B1 + seq_A1, seq_C1),
                        (seq_A2 + seq_B2, seq_C2),
                        (seq_B2 + seq_A2, seq_C2),
                    )
                ]
                w_arms[cname] = _pack_arm(rs_c)

            rs_pc = [
                _probe_checked(_evolve(cfg_live, Z0, K0, h, b, dt), q_probe, dt=dt, n_steps=n_steps)
                for h, b in (
                    (perm_chance_1a, seq_C1),
                    (perm_chance_1b, seq_C1),
                    (perm_chance_2a, seq_C2),
                    (perm_chance_2b, seq_C2),
                )
            ]
            w_arms["permuted_chance_null"] = _pack_arm(rs_pc)

            rs_ps = [
                _probe_checked(_evolve(cfg_live, Z0, K0, h, b, dt), q_probe, dt=dt, n_steps=n_steps)
                for h, b in (
                    (perm_chance_1a, seq_C1),
                    (perm_chance_1b, seq_C1),
                    (perm_shared_2a, seq_C2),
                    (perm_shared_2b, seq_C2),
                )
            ]
            w_arms["permuted_shared_order"] = _pack_arm(rs_ps)

            return {
                "seed": int(seed),
                "birth_endogenous_tangent": float(birth_tang),
                "max_transplant_z_gap": float(w_trans_z_gap),
                "max_p_hist_ab_ba_comm_gap": float(w_p_hist_gap),
                "arms": w_arms,
            }, {
                "m_ab1": m_ab1,
                "m_ba1": m_ba1,
                "m_ab2": m_ab2,
                "m_ba2": m_ba2,
                "r_ab1": pr_ab1.frontier,
                "r_ba1": pr_ba1.frontier,
                "r_ab2": pr_ab2.frontier,
                "r_ba2": pr_ba2.frontier,
            }

        rec01, aux01 = _run_resolution(0.1)
        rec005, aux005 = _run_resolution(0.05)

        for key in ("m_ab1", "m_ba1", "m_ab2", "m_ba2"):
            k_d = float(np.linalg.norm(aux01[key].K - aux005[key].K, "fro")) / max(float(np.linalg.norm(aux005[key].K, "fro")), 1e-12)
            a_d = float(np.linalg.norm(aux01[key].A - aux005[key].A, "fro")) / max(float(np.linalg.norm(aux005[key].A, "fro")), 1e-12)
            res_k_drifts.append(k_d)
            res_a_drifts.append(a_d)
        t1_rep1 = aux01["r_ab1"].bivector_integral - aux01["r_ba1"].bivector_integral
        t2_rep1 = aux005["r_ab1"].bivector_integral - aux005["r_ba1"].bivector_integral
        ip_rep1 = float(np.sum(t1_rep1 * t2_rep1))
        dn01_r1 = float(rec01["arms"]["living_frontier_ro"]["diff_norm"])
        dn005_r1 = float(rec005["arms"]["living_frontier_ro"]["diff_norm"])
        err_tc_r1, cos_rep1 = _canonical_train_contrast_cos(ip_rep1, dn01_r1, dn005_r1)
        _check(err_tc_r1 is None, f"Cross-resolution contrast Cauchy-Schwarz failed on seed={seed}: {err_tc_r1}")
        rec01["train_contrast_inner_dt01_vs_dt005"] = ip_rep1
        rec01["train_contrast_cos_dt01_vs_dt005"] = float(cos_rep1)
        if cos_rep1 <= 0.0:
            res_train_contrast_reversals += 1
        for ra, rb in (("r_ab1", "r_ba1"), ("r_ab2", "r_ba2")):
            t1 = aux01[ra].bivector_integral - aux01[rb].bivector_integral
            t2 = aux005[ra].bivector_integral - aux005[rb].bivector_integral
            n1 = float(np.linalg.norm(t1))
            n2 = float(np.linalg.norm(t2))
            res_t_cosines.append(float(np.sum(t1 * t2) / max(n1 * n2, 1e-30)))
            res_t_amp_drifts.append(abs(n1 - n2) / max(n2, 1e-12))

        # Conditional Post-Birth O(D) Covariance Audit at BOTH dt=0.1 AND dt=0.05 (R3-P1-3)!
        Q_ref = build_householder_reflection(D, seed=int(seed) + 100000)
        Q_rot, _ = np.linalg.qr(np.random.default_rng(int(seed) + 200000).standard_normal((D, D)))
        if float(np.linalg.det(Q_rot)) < 0.0:
            Q_rot[:, 0] *= -1.0

        for dt_c, rec_c, aux_c, ref_bkt, rot_bkt in (
            (0.1, rec01, aux01, cond_cov_dt01_ref, cond_cov_dt01_rot),
            (0.05, rec005, aux005, cond_cov_dt005_ref, cond_cov_dt005_rot),
        ):
            n_sub_c = int(round(0.6 / dt_c))
            n_stp_c = int(round(8.0 / dt_c))
            w_cov_errs: dict[str, float] = {}
            for cname_c, Q_mat, err_bucket in (("reflection_max_err", Q_ref, ref_bkt), ("proper_rot_max_err", Q_rot, rot_bkt)):
                w_max_err = 0.0
                for seq_h, seq_b, r_base in (
                    (seq_A1 + seq_B1, seq_C1, aux_c["r_ab1"]),
                    (seq_B1 + seq_A1, seq_C1, aux_c["r_ba1"]),
                    (seq_A2 + seq_B2, seq_C2, aux_c["r_ab2"]),
                    (seq_B2 + seq_A2, seq_C2, aux_c["r_ba2"]),
                ):
                    m_q = LivingZeroNNPerturbationSensor(Z0, K0, config=cfg_live)
                    m_q.apply_orthogonal_frame(Q_mat)
                    m_q.stream_sequence([Q_mat @ v for v in (list(seq_h) + list(seq_b))], steps_per_item=n_sub_c, dt=dt_c)
                    r_q = _probe_checked(m_q, Q_mat @ q_probe, dt=dt_c, n_steps=n_stp_c)
                    e_cur = max(
                        float(np.linalg.norm(r_q.bivector_integral - Q_mat @ r_base.bivector_integral @ Q_mat.T, ord="fro")),
                        float(np.linalg.norm(r_q.probe_tangent_vector - Q_mat @ r_base.probe_tangent_vector)),
                        float(np.linalg.norm(r_q.onset_raw_token.u_recovered - Q_mat @ r_base.onset_raw_token.u_recovered)),
                        abs(r_q.transient_mass - r_base.transient_mass),
                        abs(r_q.cue_power_noise_ratio - r_base.cue_power_noise_ratio),
                    )
                    w_max_err = max(w_max_err, e_cur)
                err_bucket.append(w_max_err)
                w_cov_errs[cname_c] = float(w_max_err)
            rec_c["conditional_cov"] = {
                "reflection_max_err": w_cov_errs["reflection_max_err"],
                "proper_rot_max_err": w_cov_errs["proper_rot_max_err"],
                "trajectories_checked_per_transform": 4,
            }

        # Independent Transformed-Input Birth-Solve Audit for BOTH det=-1 AND det=+1 (R3-P1-4)!
        for tname, Q_mat in (("reflection_det_neg1", Q_ref), ("proper_rotation_det_pos1", Q_rot)):
            Z0_ind, binfo_ind = solve_burg_anchors_pure_np(
                K0,
                dim=D,
                alpha_burg=cfg_live.alpha_burg,
                eps_anc_scale=cfg_live.eps_anc_scale,
                gamma_mean=cfg_live.gamma_mean,
                d0_norm=cfg_live.d0_norm,
                coupling_norm_mode=cfg_live.coupling_norm_mode,
                steps=1000,
                dt=0.25,
                tol=1e-6,
                Z_init=X_init @ Q_mat.T,
            )
            _check(bool(binfo_ind["converged"]), f"Independent {tname} birth solve failed on seed={seed}")
            m_ind = LivingZeroNNPerturbationSensor(Z0_ind, K0, config=cfg_live)
            st_res = m_ind.endogenous_equilibrium_residual()
            Z_tgt = Z0 @ Q_mat.T
            indep_birth_stats[tname]["res"].append(float(st_res))
            indep_birth_stats[tname]["gram"].append(float(np.linalg.norm(Z0_ind @ Z0_ind.T - Z0 @ Z0.T, ord="fro")))
            indep_birth_stats[tname]["coord"].append(float(np.linalg.norm(Z0_ind - Z_tgt, ord="fro")))
            indep_birth_stats[tname]["procrustes"].append(_procrustes_aligned_err(Z0_ind, Z_tgt))
            m_ind.stream_sequence([Q_mat @ v for v in (seq_A1 + seq_B1 + seq_C1)], steps_per_item=6, dt=0.1)
            r_ind = _probe_checked(m_ind, Q_mat @ q_probe, dt=0.1, n_steps=80)
            indep_birth_stats[tname]["biv"].append(
                float(np.linalg.norm(r_ind.bivector_integral - Q_mat @ aux01["r_ab1"].bivector_integral @ Q_mat.T, ord="fro"))
            )

        for s_label, sig in (("0.0", 0.0), ("1e-8", 1e-8), ("1e-5", 1e-5), ("1e-3", 1e-3)):
            base_s = int(seed) * 19 + int(round(sig * 1e9))
            rns = [
                _probe_checked(aux01[k], q_probe, dt=0.1, n_steps=80, measurement_noise_std=sig, noise_rng=np.random.default_rng(base_s + i + 1))
                for i, k in enumerate(("m_ab1", "m_ba1", "m_ab2", "m_ba2"))
            ]
            v_n = [bool(x.onset_raw_token.valid) for x in rns]
            sc_n = _score_order_pair(
                rns[0].bivector_integral, rns[1].bivector_integral, rns[2].bivector_integral, rns[3].bivector_integral,
                valid_flags=v_n,
            )
            o_n = _onset_stats_record(rns, q_probe)
            fb_cos = float(np.median([float(np.dot(x.onset_raw_token.mean_fallback, q_probe)) for x in rns]))
            biv_err = float(np.mean([
                float(np.linalg.norm(rns[i].bivector_integral - aux01[k].bivector_integral, ord="fro"))
                for i, k in enumerate(("r_ab1", "r_ba1", "r_ab2", "r_ba2"))
            ]))
            noise_stress_rows[s_label].append({
                "onset_valid_rate": float(o_n["n_valid"]) / 4.0,
                "onset_cv_rate": float(o_n["n_multiview_cv"]) / 4.0,
                "onset_raw_cos": o_n["median_raw_cos"],
                "mean_fallback_cos": fb_cos,
                "fitted_ratio_res": o_n["max_fitted_plane_ratio_residual"],
                "ho_err": o_n["max_heldout_third_site_err"],
                "transient_blind_sep": float(sc_n["blind_sep"]),
                "transient_blind_snr": float(sc_n["blind_snr"]),
                "biv_err": biv_err,
            })

        rows_01.append(rec01)
        rows_005.append(rec005)

    summary_01 = _aggregate_f1_summary(rows_01)
    summary_005 = _aggregate_f1_summary(rows_005)
    blocks = _compute_f1_blocks(rows_01, rows_005)
    flips = _compute_f1_heldout_flips(rows_01, rows_005)
    contrasts_f1 = _compute_f1_contrasts(rows_01)
    exploratory_f1 = {
        "frontier_vs_flat_matched_scmargin": _exact_wilcoxon_signed_rank_twosided([r["arms"]["living_frontier_ro"]["scale_inv_order_margin"] - r["arms"]["living_flat_matched_ro"]["scale_inv_order_margin"] for r in rows_01]),
        "frontier_vs_flat_matched_snr": _exact_wilcoxon_signed_rank_twosided([r["arms"]["living_frontier_ro"]["blind_snr"] - r["arms"]["living_flat_matched_ro"]["blind_snr"] for r in rows_01]),
        "frontier_vs_static_fullZ_scmargin": _exact_wilcoxon_signed_rank_twosided([r["arms"]["living_frontier_ro"]["scale_inv_order_margin"] - r["arms"]["static_full_Z"]["scale_inv_order_margin"] for r in rows_01]),
        "frontier_vs_froz_equil_norm_diff": _exact_wilcoxon_signed_rank_twosided([r["arms"]["living_frontier_ro"]["diff_norm"] - r["arms"]["frozen_equil_norm_matched_K"]["diff_norm"] for r in rows_01]),
        "frontier_vs_froz_avg_living_replay_diff": _exact_wilcoxon_signed_rank_twosided([r["arms"]["living_frontier_ro"]["diff_norm"] - r["arms"]["frozen_avg_living_K_replay"]["diff_norm"] for r in rows_01]),
        "frontier_vs_frozen_probe_diff": _exact_wilcoxon_signed_rank_twosided([r["arms"]["living_frontier_ro"]["diff_norm"] - r["arms"]["living_history_frozen_probe"]["diff_norm"] for r in rows_01]),
        "frontier_vs_dyn_gm_ext_diff": _exact_wilcoxon_signed_rank_twosided([r["arms"]["living_frontier_ro"]["diff_norm"] - r["arms"]["dyn_gm_ext"]["diff_norm"] for r in rows_01]),
        "frontier_vs_dyn_no_meta_snr": _exact_wilcoxon_signed_rank_twosided([r["arms"]["living_frontier_ro"]["blind_snr"] - r["arms"]["dyn_no_meta"]["blind_snr"] for r in rows_01]),
        "frontier_vs_perm_shared_scmargin": _exact_wilcoxon_signed_rank_twosided([r["arms"]["living_frontier_ro"]["scale_inv_order_margin"] - r["arms"]["permuted_shared_order"]["scale_inv_order_margin"] for r in rows_01]),
    }

    noise_summary = {}
    for s_label, nrows in noise_stress_rows.items():
        cos_v = [x["onset_raw_cos"] for x in nrows if x["onset_raw_cos"] is not None]
        fr_v = [x["fitted_ratio_res"] for x in nrows if x["fitted_ratio_res"] is not None]
        ho_v = [x["ho_err"] for x in nrows if x["ho_err"] is not None]
        noise_summary[s_label] = {
            "onset_valid_rate": float(np.mean([x["onset_valid_rate"] for x in nrows])),
            "onset_multiview_cv_rate": float(np.mean([x["onset_cv_rate"] for x in nrows])),
            "median_onset_raw_cos": float(np.median(cos_v)) if cos_v else None,
            "median_mean_fallback_cos": float(np.median([x["mean_fallback_cos"] for x in nrows])),
            "median_fitted_plane_ratio_residual": float(np.median(fr_v)) if fr_v else None,
            "median_ho_err": float(np.median(ho_v)) if ho_v else None,
            "transient_blind_sep_rate": float(np.mean([x["transient_blind_sep"] for x in nrows])),
            "median_transient_blind_snr": float(np.median([x["transient_blind_snr"] for x in nrows])),
            "median_biv_err": float(np.median([x["biv_err"] for x in nrows])),
        }

    indep_summary = {
        tname: {
            "max_streaming_residual": float(max(bkt["res"])),
            "max_birth_gram_err": float(max(bkt["gram"])),
            "median_birth_gram_err": float(np.median(bkt["gram"])),
            "max_birth_raw_coord_err": float(max(bkt["coord"])),
            "max_birth_procrustes_aligned_err": float(max(bkt["procrustes"])),
            "max_full_pipeline_biv_err": float(max(bkt["biv"])),
        }
        for tname, bkt in indep_birth_stats.items()
    }

    return {
        "n_worlds": len(seeds),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "summary_dt01": summary_01,
        "summary_dt005": summary_005,
        "blocks": blocks,
        "paired_contrasts_holm": contrasts_f1,
        "exploratory_contrasts": exploratory_f1,
        "conditional_post_birth_cov": {
            "dt01": {
                "reflection_max_err": float(max(cond_cov_dt01_ref)),
                "proper_rot_max_err": float(max(cond_cov_dt01_rot)),
                "trajectories_checked_per_transform": 4 * len(seeds),
            },
            "dt005": {
                "reflection_max_err": float(max(cond_cov_dt005_ref)),
                "proper_rot_max_err": float(max(cond_cov_dt005_rot)),
                "trajectories_checked_per_transform": 4 * len(seeds),
            },
        },
        "independent_birth_solve_sensitivity": {
            **indep_summary,
            "scope_note": "Primary <=1e-11 O(D) covariance guarantee applies conditionally given a fixed birth atlas; independent transformed-input birth solves are audited separately above.",
        },
        "resolution_heldout_decision_flips_dt01_vs_dt005": int(flips),
        "resolution_train_contrast_reversals_dt01_vs_dt005": int(res_train_contrast_reversals),
        "resolution_convergence": {
            "median_K_rel_drift_dt01_vs_dt005": float(np.median(res_k_drifts)),
            "median_A_rel_drift_dt01_vs_dt005": float(np.median(res_a_drifts)),
            "median_biv_diff_cos_dt01_vs_dt005": float(np.median(res_t_cosines)),
            "median_biv_diff_amp_rel_drift_dt01_vs_dt005": float(np.median(res_t_amp_drifts)),
        },
        "birth_max_endogenous_tangent": float(max(birth_max_tangents)),
        "max_sherman_morrison_telescoping_err": float(max_telescoping_err),
        "max_p_hist_ab_ba_comm_gap": float(max_p_hist_comm_gap),
        "max_transplant_z_gap": float(max_trans_z_gap),
        "max_matched_null_diff_norm": float(max_null_diff),
        "noise_stress_curve": noise_summary,
        "per_world_dt01": rows_01,
        "per_world_dt005": rows_005,
    }


# ---------------------------------------------------------------------------
# Family 2: Matched-Unigram Relational 4-Way Donor-History Separation
# ---------------------------------------------------------------------------


def run_family2(seeds: Sequence[int]) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg_live = LivingSensorConfig()
    cfg_sym_only = LivingSensorConfig(living_k=True, living_a=False)
    cfg_froz_dorm = LivingSensorConfig(living_k=False, living_a=False)
    cfg_froz_chiral = LivingSensorConfig(living_k=False, living_a=True)

    rows: list[dict[str, Any]] = []
    max_p_hist_donor_gap = 0.0
    max_trans_z_gap = 0.0
    birth_max_tangents: list[float] = []

    for seed in seeds:
        Z0, K0, _, rng, birth_tang = _make_birth_world(seed, N=24, D=12)
        birth_max_tangents.append(birth_tang)
        D = Z0.shape[1]
        Q_orth, _ = np.linalg.qr(rng.standard_normal((D, 6)))
        mu_A, mu_B, mu_C, mu_D, mu_E = [Q_orth[:, i] for i in range(5)]
        sub5 = Q_orth[:, :5]

        def _j5(mu: np.ndarray, sc: float) -> np.ndarray:
            return _unit_vec(mu + sc * (sub5 @ rng.standard_normal(5)))

        t1 = [[_j5(ax, 0.08) for _ in range(3)] for ax in (mu_A, mu_B, mu_C, mu_D)]
        t2 = [[_j5(ax, 0.08) for _ in range(3)] for ax in (mu_A, mu_B, mu_C, mu_D)]
        e1 = [_j5(mu_E, 0.06) for _ in range(4)]
        e2 = [_j5(mu_E, 0.06) for _ in range(4)]
        q_don = _unit_vec(0.45 * mu_A + 0.45 * mu_B + 0.45 * mu_C + 0.45 * mu_D + 0.40 * mu_E)

        def _make_donors(ts: list[list[np.ndarray]]) -> list[list[np.ndarray]]:
            a, b, c, d = ts
            return [a + b + c + d, a + c + b + d, a + d + b + c, b + a + d + c]

        ds1 = _make_donors(t1)
        ds2 = _make_donors(t2)
        dp1 = [_sattolo_derangement(seq, rng) for seq in ds1]
        dp2 = [_sattolo_derangement(seq, rng) for seq in ds2]
        reassign_perm = _sattolo_derangement([0, 1, 2, 3], rng)

        m1_live, m2_live = [], []
        for di in range(4):
            m1 = LivingZeroNNPerturbationSensor(Z0, K0, config=cfg_live)
            m1.stream_sequence(ds1[di] + e1, steps_per_item=5, dt=0.1)
            m1_live.append(m1)
            m2 = LivingZeroNNPerturbationSensor(Z0, K0, config=cfg_live)
            m2.stream_sequence(ds2[di] + e2, steps_per_item=5, dt=0.1)
            m2_live.append(m2)

        w_p_hist_donor_gap = 0.0
        w_trans_z_gap = 0.0
        for rep_list in (m1_live, m2_live):
            for i in range(4):
                for j in range(i + 1, 4):
                    pg = float(np.linalg.norm(rep_list[i].P_hist - rep_list[j].P_hist, ord="fro"))
                    w_p_hist_donor_gap = max(w_p_hist_donor_gap, pg)
                    max_p_hist_donor_gap = max(max_p_hist_donor_gap, pg)
                    _check(pg < 1e-11, f"Donor P_hist mismatch {pg:.3e}")

        P_canon_1 = sum(m.P_hist for m in m1_live) / 4.0
        P_canon_2 = sum(m.P_hist for m in m2_live) / 4.0
        k_tgt = float(np.mean([float(np.linalg.norm(m.K, "fro")) for m in m1_live]))
        K_norm_matched = K0 * (k_tgt / max(float(np.linalg.norm(K0, "fro")), 1e-12))

        def _score_arm(
            arm_id: int,
            r1s: Sequence[np.ndarray],
            r2s: Sequence[np.ndarray],
            *,
            is_skew: bool,
            v1: Optional[Sequence[bool]] = None,
            v2: Optional[Sequence[bool]] = None,
        ) -> dict[str, Any]:
            return _score_4way_donor_unified(
                r1s,
                r2s,
                rel_noise_std=0.10,
                abs_noise_frob=0.01,
                rng_rel=np.random.default_rng(int(seed) * 97 + arm_id * 2),
                rng_abs=np.random.default_rng(int(seed) * 97 + arm_id * 2 + 1),
                is_skew_matrix=is_skew,
                valid_1=v1,
                valid_2=v2,
            )

        p1_pair = [_probe_paired_checked(m, q_don, dt=0.1, n_steps=80) for m in m1_live]
        p2_pair = [_probe_paired_checked(m, q_don, dt=0.1, n_steps=80) for m in m2_live]
        v1_f = [bool(x.frontier.onset_raw_token.valid) for x in p1_pair]
        v2_f = [bool(x.frontier.onset_raw_token.valid) for x in p2_pair]

        w_arms: dict[str, Any] = {}
        w_arms["living_frontier_ro"] = _score_arm(
            1, [x.frontier.bivector_integral for x in p1_pair], [x.frontier.bivector_integral for x in p2_pair],
            is_skew=True, v1=v1_f, v2=v2_f,
        )
        w_arms["living_flat_matched_ro"] = _score_arm(
            2, [x.flat_gain_matched.bivector_integral for x in p1_pair], [x.flat_gain_matched.bivector_integral for x in p2_pair],
            is_skew=True, v1=v1_f, v2=v2_f,
        )
        w_arms["donor_reassigned_null"] = _score_arm(
            3,
            [x.frontier.bivector_integral for x in p1_pair],
            [p2_pair[reassign_perm[i]].frontier.bivector_integral for i in range(4)],
            is_skew=True,
            v1=v1_f,
            v2=[v2_f[reassign_perm[i]] for i in range(4)],
        )
        w_arms["static_full_Z"] = _score_arm(4, [m.Z.copy() for m in m1_live], [m.Z.copy() for m in m2_live], is_skew=False)
        w_arms["static_gram_ZZt"] = _score_arm(5, [m.Z @ m.Z.T for m in m1_live], [m.Z @ m.Z.T for m in m2_live], is_skew=False)
        w_arms["static_pull_q"] = _score_arm(6, [m.static_endpoint_readout(q_don) for m in m1_live], [m.static_endpoint_readout(q_don) for m in m2_live], is_skew=False)

        for aid, tmode in ((7, "KA_only"), (8, "K_only"), (9, "A_only"), (10, "trace_only"), (11, "matched_null")):
            tr1, tr2, vt1, vt2 = [], [], [], []
            for m1, m2 in zip(m1_live, m2_live):
                t1_s, zg1, pg1 = _make_isolated_transplant(m1, Z_ref=Z0, K_ref=K0, P_hist_canon=P_canon_1, mode=tmode)
                t2_s, zg2, pg2 = _make_isolated_transplant(m2, Z_ref=Z0, K_ref=K0, P_hist_canon=P_canon_2, mode=tmode)
                w_trans_z_gap = max(w_trans_z_gap, zg1, zg2)
                w_p_hist_donor_gap = max(w_p_hist_donor_gap, pg1, pg2)
                max_trans_z_gap = max(max_trans_z_gap, zg1, zg2)
                max_p_hist_donor_gap = max(max_p_hist_donor_gap, pg1, pg2)
                o1 = _probe_checked(t1_s, q_don, dt=0.1, n_steps=80)
                o2 = _probe_checked(t2_s, q_don, dt=0.1, n_steps=80)
                tr1.append(o1.bivector_integral); vt1.append(bool(o1.onset_raw_token.valid))
                tr2.append(o2.bivector_integral); vt2.append(bool(o2.onset_raw_token.valid))
            w_arms[f"trans_{tmode}"] = _score_arm(aid, tr1, tr2, is_skew=True, v1=vt1, v2=vt2)

        for aid, cname, cfg_c, k_c, seqs1, seqs2 in (
            (12, "dyn_sym_clr_only", cfg_sym_only, K0, ds1, ds2),
            (13, "frozen_dormant_K", cfg_froz_dorm, K0, ds1, ds2),
            (14, "frozen_norm_matched_K", cfg_froz_dorm, K_norm_matched, ds1, ds2),
            (15, "frozen_sym_chiral", cfg_froz_chiral, K0, ds1, ds2),
            (16, "permuted_donor_chance_null", cfg_live, K0, dp1, dp2),
        ):
            r1s, r2s, vc1, vc2 = [], [], [], []
            for di in range(4):
                mc1 = LivingZeroNNPerturbationSensor(Z0, k_c, config=cfg_c)
                mc1.stream_sequence(seqs1[di] + e1, steps_per_item=5, dt=0.1)
                o1 = _probe_checked(mc1, q_don, dt=0.1, n_steps=80)
                r1s.append(o1.bivector_integral); vc1.append(bool(o1.onset_raw_token.valid))
                mc2 = LivingZeroNNPerturbationSensor(Z0, k_c, config=cfg_c)
                mc2.stream_sequence(seqs2[di] + e2, steps_per_item=5, dt=0.1)
                o2 = _probe_checked(mc2, q_don, dt=0.1, n_steps=80)
                r2s.append(o2.bivector_integral); vc2.append(bool(o2.onset_raw_token.valid))
            w_arms[cname] = _score_arm(aid, r1s, r2s, is_skew=True, v1=vc1, v2=vc2)

        rows.append({
            "seed": int(seed),
            "birth_endogenous_tangent": float(birth_tang),
            "max_transplant_z_gap": float(w_trans_z_gap),
            "max_p_hist_donor_gap": float(w_p_hist_donor_gap),
            "arms": w_arms,
        })

    summary = _aggregate_f2_summary(rows)
    contrasts_f2 = _compute_f2_contrasts(rows)
    exploratory_f2 = {
        "frontier_vs_flat_matched_margin": _exact_wilcoxon_signed_rank_twosided([r["arms"]["living_frontier_ro"]["cosine_margin"] - r["arms"]["living_flat_matched_ro"]["cosine_margin"] for r in rows]),
        "frontier_vs_flat_matched_fixed_noisy": _exact_wilcoxon_signed_rank_twosided([r["arms"]["living_frontier_ro"]["fixed_noisy_acc"] - r["arms"]["living_flat_matched_ro"]["fixed_noisy_acc"] for r in rows]),
    }

    return {
        "n_worlds": len(seeds),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "birth_max_endogenous_tangent": float(max(birth_max_tangents)),
        "max_p_hist_donor_gap": float(max_p_hist_donor_gap),
        "max_transplant_z_gap": float(max_trans_z_gap),
        "summary": summary,
        "paired_contrasts_holm": contrasts_f2,
        "exploratory_contrasts": exploratory_f2,
        "per_world": rows,
    }


# ---------------------------------------------------------------------------
# Family 3: Genuine Held-Out Natural-Language Prose Stream (4-Way Disjoint!)
# ---------------------------------------------------------------------------

TRAIN_PROSE_DOCS: dict[str, list[str]] = {
    "astronomy": [
        "Deep inside the glowing nebula a spinning pulsar emits regular radio pulses while faint redshift light bends around the distant galaxy.",
        "At the mountain observatory the telescope tracks an eccentric comet orbit across the northern meridian toward the bright solar corona.",
        "Careful parallax records show the binary star ring drifting past young nova remnants and dense clouds of interstellar dust.",
        "Gravitational lensing bends quasar light around the massive galaxy while spectrographs reveal ionized hydrogen and steady magnetic flux.",
        "During lunar eclipse the cold planetary shadow crosses the dark horizon as distant stars hold their fixed celestial azimuth.",
        "High altitude spectrographs detect subtle Doppler waves in the solar corona while hot accretion disks radiate ultraviolet light.",
        "Across the spiral galaxy young stars illuminate the surrounding nebula and push warm interstellar dust along the outer orbital ring.",
        "Every pulsar pulse arrives through the observatory telescope with tiny redshift shifts caused by the curving gravitational horizon.",
        "Near the eclipse meridian the comet tail brightens under solar ultraviolet light and steady hydrogen plasma flux.",
        "The distant quasar shines beyond the dark spiral arm where binary star orbits slowly drift through thin interstellar dust.",
        "Planetary rings scatter faint solar light while the observatory spectrograph measures sharp hydrogen lines across the northern azimuth.",
        "Expanding nova remnants energize the glowing nebula until radio pulses trace magnetic flux along the galactic horizon.",
        "Astronomers watch the eccentric comet cross the celestial meridian while gravitational lensing magnifies the background quasar light.",
        "Cold interstellar dust dims the distant galaxy yet strong pulsar radio waves pass freely into the mountain telescope.",
    ],
    "botany": [
        "Living xylem vessels lift mineral water upward from damp forest roots toward the sunlit canopy while phloem channels carry sweet sap.",
        "Pale green lichen clings to wet cedar bark where tiny fern spores germinate beside mossy soil and tangled underground rhizomes.",
        "In early spring the tender cambium ring thickens beneath woody stems as bright petals open around pollen stamens and green sepals.",
        "Broad tropical fronds transpire warm vapor through leaf stomata while deep taproots anchor the tall woodland grove against wind.",
        "Decaying fallen timber feeds dense fungal mycelia that exchange mineral soil nutrients with young seedling roots across the forest floor.",
        "Alpine wildflowers store starch inside dormant underground tubers before spring sunlight triggers rapid stem growth and seed dispersal.",
        "Deep woodland roots draw cool water from damp mossy soil and supply green leaf canopies through slender woody xylem vessels.",
        "Beneath rough cedar bark the living cambium ring forms new phloem vessels while bright spring petals release golden pollen.",
        "Humid forest air settles over fern fronds and pale lichen growing along damp fallen timber beside tender seedling stems.",
        "Tiny leaf stomata open under morning sunlight so warm water vapor rises from the tall canopy while sap flows down to taproots.",
        "Underground fungal mycelia weave around woody roots and dormant rhizomes to carry mineral soil nutrients toward flowering stems.",
        "Delicate fern spores drift through the shaded woodland grove until wet mossy bark and damp soil nourish new green fronds.",
        "Summer petals surround pollen stamens above green sepals while thick woody stems transport sweet phloem sap from sunlit leaves.",
        "Across the forest floor tall cedar canopies filter warm sunlight onto mossy timber, spreading taproots, and tender wildflowers.",
        "Through woody cambium stems and xylem vessels forest roots lift damp soil water to bright spring petals and green sepals beneath the cedar canopy.",
        "Beneath mossy cedar bark tender flowering petals, pollen stamens, and delicate fern spores share cool woodland soil with spreading taproots and rhizomes.",
    ],
    "acoustics": [
        "A resonant spruce soundboard shapes warm violin timbre as bright upper overtones shimmer across the timber concert hall.",
        "When the brass choir holds a major octave the standing acoustic wave settles into a clean harmonic cadence without harsh beating.",
        "Gentle cello vibrato softens the slow fugue subject while crisp percussion pulses mark the shifting contrapuntal tempo.",
        "Inside a narrow organ pipe the oscillating air column produces bright odd harmonics whose resonant pitch shifts with room warmth.",
        "The soprano aria climbs through an ascending diatonic scale before descending softly into a quiet unresolved minor chord.",
        "Heavy velvet curtains damp sharp echo reflections so listeners hear clear vocal articulation and balanced chamber resonance.",
        "Rich violin overtones blend with mellow cello vibrato while the resonant spruce soundboard fills the vaulted concert hall.",
        "A pure standing wave inside the organ pipe tunes the brass octave and clarifies every harmonic chord in the slow fugue.",
        "Steady percussion pulses guide the contrapuntal tempo as the soprano vocal aria traces a bright diatonic scale and cadence.",
        "Balanced chamber resonance allows crisp articulation from quiet minor chords without harsh acoustic beating or muddied echo.",
        "Warm timbre radiates from the bowed cello and violin while odd harmonics ring cleanly across the velvet damped concert hall.",
        "During the quiet fugue cadence the brass choir sustains an octave chord beneath gentle soprano vibrato and soft percussion.",
        "Every oscillating air column shapes harmonic pitch so the organ pipe and spruce soundboard answer with luminous acoustic timbre.",
        "Clear contrapuntal lines rise through the diatonic scale as listeners savor warm chamber overtones and delicate vocal articulation.",
        "Inside the timber concert hall crisp percussion pulses and soprano vocal aria lines blend with cello vibrato, violin overtones, and the spruce soundboard.",
        "An ascending diatonic scale from the brass choir and narrow organ pipe answers the slow fugue cadence with rich chamber resonance and warm timbre.",
    ],
    "maritime": [
        "The wooden sailing vessel heels steadily into salt wind while her deep oak keel resists sideways leeway drift near the rocky shoal.",
        "Heavy iron ballast stabilizes the broad hull as the helmsman adjusts the oak rudder against a surging coastal tide current.",
        "At dusk the navigator reads the brass sextant above the dark horizon before coiling thick hemp hawsers along the starboard deck.",
        "Breaking ocean waves foam over the submerged coral reef while a distant harbor beacon blinks through cold evening fog.",
        "Tight canvas rigging hums under brisk trade winds as the steel anchor chain rattles down into sandy estuary shallows.",
        "Twin bronze propellers drive the cargo hull smoothly through narrow channel swells past red buoys and weathered stone breakwaters.",
        "Strong coastal tide currents push the sailing vessel past the outer coral reef while the helmsman holds the oak rudder steady.",
        "Across the wet starboard deck salt wind fills the canvas rigging and tests the iron ballast and deep oak keel.",
        "Through thick harbor fog the navigator watches the distant red beacon and checks the brass sextant above ocean swells.",
        "Heavy hemp hawsers secure the broad wooden hull beside stone breakwaters as anchor chains settle onto the sandy estuary shoal.",
        "Surging ocean waves lift the cargo vessel along the narrow channel buoys while bronze propellers overcome strong leeway drift.",
        "Beneath dusk fog the starboard rigging creaks in brisk trade winds until the harbor beacon guides the helmsman past rocky reefs.",
        "Deep iron ballast keeps the sailing hull balanced in coastal swells while tight hawsers and steel anchor chains hold against tide current.",
        "Clear brass sextant sightings steer the wooden vessel safely around submerged coral shoals toward calm harbor breakwaters.",
        "Through cold harbor fog the wooden sailing vessel steers by brass sextant past red channel buoys, stone breakwaters, and the outer coral reef.",
        "Heavy iron ballast and deep oak keel steady the hull in surging coastal tide currents while hemp hawsers and steel anchor chains rattle on the starboard deck.",
    ],
    "bridge": [
        "A steady current carries the bright pulse across the open field while a thin wave crosses the central ring.",
        "Measured scale and gradual drift guide the lone vessel under clear light toward the quiet central station.",
        "Every wave leaves a faint pulse along the dark channel as a slow current turns the steady compass needle.",
        "Under calm morning light the fragile vessel follows a gentle drift across the shifting boundary scale.",
        "A clear pulse moves through the quiet ring while faint light illuminates the open central boundary.",
        "Gentle wave motion and steady current align the compass scale beside the calm central field.",
    ],
}

# Archived historical dev exclusion manifest: first 18 entries reconstruct the exact archived v2
# dry-run test corpus (`011002Z`, sha256 `9f149bd7...`); remaining 8 archive earlier dev drafts (R5-P2-2).
HISTORICAL_DEV_PROSE_SENTENCES: tuple[str, ...] = (
    "A faint quasar shines behind the expanding nebula while pulsar radio pulses sweep steadily past the observatory telescope.",
    "Redshift measurements along the distant spiral galaxy trace an eccentric comet orbit crossing the bright northern meridian.",
    "Solar corona flares illuminate the dark eclipse horizon as interstellar dust scatters faint ultraviolet light around the star ring.",
    "Careful parallax observations map the young nova remnant drifting slowly across the deep celestial azimuth.",
    "Slender xylem vessels draw cool forest water toward the upper canopy while living phloem channels nourish underground rhizomes.",
    "Damp cedar bark shelters pale lichen colonies and delicate fern spores beside mossy woodland timber and spreading taproots.",
    "Beneath woody stems the active cambium ring expands as spring petals surround golden stamens and fresh green sepals.",
    "Wide sunlit fronds release moist vapor through tiny leaf stomata while fungal mycelia nourish young forest seedlings.",
    "Warm harmonic overtones bloom from the spruce soundboard while steady cello vibrato carries the slow fugue cadence.",
    "Inside the vaulted concert hall a pure standing wave lifts the brass octave into bright balanced chamber resonance.",
    "Crisp percussion pulses anchor the shifting contrapuntal tempo as the clear soprano aria climbs the ascending diatonic scale.",
    "Oscillating air columns inside narrow organ pipes enrich the mellow timbre before settling on a quiet minor chord.",
    "The stout oak vessel leans into brisk trade winds while heavy iron ballast steadies her deep keel over the sandy shoal.",
    "Salt spray sweeps across the starboard deck as the helmsman turns the wooden rudder against a strong coastal tide current.",
    "Coiled hemp hawsers rest beside the bronze anchor chain while ocean waves break brightly along the outer coral reef.",
    "Through cold harbor fog the brass sextant tracks the distant beacon past weathered stone breakwaters and narrow channel buoys.",
    "Through quiet twilight the lantern illuminates a worn compass and open ledger beside the calm harbor clock.",
    "A clear morning light crosses the quiet station while the steady compass needle marks the shifting boundary.",
    "Redshift records along the distant spiral galaxy trace an eccentric comet orbit crossing the bright northern celestial meridian.",
    "Gravitational lensing magnifies distant stars while spectrographs measure ionized hydrogen flux and slow orbital drift across the azimuth.",
    "Wet cedar bark shelters pale green lichen and delicate fern spores beside mossy soil, fallen timber, and deep woodland taproots.",
    "Broad sunlit fronds release warm water vapor through tiny leaf stomata while fungal mycelia nourish tender seedlings across the grove.",
    "Inside the concert hall a pure standing acoustic wave lifts the brass choir octave into balanced chamber resonance without beating.",
    "Oscillating air columns inside narrow organ pipes enrich mellow violin timbre before settling quietly onto an unresolved minor chord.",
    "Salt wind sweeps across the starboard deck as the helmsman steers the oak rudder against a surging coastal tide current.",
    "Through cold harbor fog the navigator reads the brass sextant toward the distant beacon past stone breakwaters and channel buoys.",
)

# Strictly DRY-RUN / DEVELOPMENT held-out prose (0 overlap with TRAIN or CONF!)
DRY_HELD_OUT_PROSE_PASSAGES: dict[str, list[str]] = {
    "astronomy": [
        "A faint quasar glows behind the expanding nebula while pulsar radio pulses sweep steadily into the mountain observatory telescope.",
        "Solar corona flares brighten the dark eclipse horizon as interstellar dust scatters faint ultraviolet light around the binary star ring.",
    ],
    "botany": [
        "Slender xylem vessels draw cool water from damp forest roots toward the sunlit canopy while phloem sap feeds underground rhizomes.",
        "Beneath woody stems the living cambium ring expands as bright spring petals surround golden pollen stamens and fresh green sepals.",
    ],
    "acoustics": [
        "Warm harmonic overtones bloom from the spruce soundboard while gentle cello vibrato carries the slow fugue cadence through the hall.",
        "Crisp percussion pulses guide the shifting contrapuntal tempo as the clear soprano vocal aria climbs the ascending diatonic scale.",
    ],
    "maritime": [
        "The wooden oak vessel heels into brisk trade winds while heavy iron ballast steadies her deep keel above the sandy shoal.",
        "Thick hemp hawsers rest beside the steel anchor chain while breaking ocean waves foam across the outer coral reef.",
    ],
    "bridge": [
        "A clear morning light crosses the quiet central station beside the steady boundary.",
        "A gentle pulse follows a slow drift along the open central field under calm morning light.",
    ],
}

# Brand-new 100% unseen CONFIRMATORY held-out prose (0 overlap with TRAIN, DRY, OR HISTORICAL_DEV!)
CONF_HELD_OUT_PROSE_PASSAGES: dict[str, list[str]] = {
    "astronomy": [
        "Beyond the glowing nebula young binary stars scatter ultraviolet light through cold interstellar dust along the outer spiral arm.",
        "During lunar eclipse the mountain observatory spectrograph catches radio pulses arriving from a spinning pulsar near the galactic horizon.",
        "Bright solar corona waves sweep past the comet tail while hot accretion disks radiate steady magnetic flux into deep space.",
        "Careful parallax shifts reveal expanding nova remnants drifting slowly across the northern meridian under faint quasar light.",
        "Around the massive spiral galaxy gravitational lensing curves faint redshift light while ionized hydrogen lines trace the planetary ring.",
        "Cold interstellar dust dims background stars yet steady pulsar radio waves cross the celestial azimuth into the mountain telescope.",
    ],
    "botany": [
        "In early spring damp forest roots pull mineral water through woody xylem vessels to feed swelling cambium stems and green sepals.",
        "Humid woodland air glides past mossy bark and decaying timber where underground tubers and tangled rhizomes store winter starch.",
        "Golden pollen gathers on bright flowering petals above slender stems as sweet phloem sap travels downward from sunlit canopies.",
        "Tall cedar groves filter morning sunlight onto alpine wildflowers, damp mossy soil, and young fern fronds across the forest floor.",
        "Deep woodland taproots anchor wet cedar bark while microscopic fern spores and pale lichen spread beside fungal mycelia.",
        "Beneath sunlit leaves tiny stomata release warm water vapor as mineral soil nutrients climb through living xylem vessels.",
    ],
    "acoustics": [
        "Heavy velvet curtains damp sharp echo reflections so listeners hear clear vocal articulation from the soprano aria and bowed cello.",
        "Bright upper overtones shimmer above the spruce soundboard as the slow fugue subject glides smoothly through a warm harmonic cadence.",
        "Steady percussion pulses support shifting contrapuntal lines while odd harmonics from the brass choir ring across the vaulted hall.",
        "Delicate cello vibrato answers the ascending diatonic scale with resonant pitch and luminous chamber timbre in the quiet hall.",
        "Inside the timber concert hall a clean standing wave tunes the narrow organ pipe and balances violin overtones without harsh beating.",
        "During the quiet minor chord the brass choir holds a pure octave beneath crisp vocal articulation and mellow violin timbre.",
    ],
    "maritime": [
        "Tight canvas rigging hums under coastal swells while twin bronze propellers push the broad wooden hull past rocky estuary shoals.",
        "At dusk strong ocean waves lift the cargo vessel along narrow harbor channels as heavy iron ballast resists sideways leeway drift.",
        "Coiled hemp hawsers and steel anchor chains secure the sailing hull near weathered breakwaters while the red beacon blinks through fog.",
        "A steady brass sextant bearing guides the helmsman around submerged coral reefs and sandy shallows beneath brisk trade winds.",
        "Deep oak keels hold the wooden sailing vessel steady against surging coastal tide currents across wet starboard decks.",
        "Through evening harbor fog the navigator watches red channel buoys while tight canvas rigging answers brisk salt wind.",
    ],
    "bridge": [
        "Steady current and faint wave motion carry a clear pulse across the quiet central ring.",
        "Under clear morning light a lone vessel follows gradual drift beside the calm central scale.",
        "Along the open boundary a soft pulse crosses the quiet field toward the central station.",
        "Measured scale and gentle wave motion align the compass needle beside the calm central current.",
    ],
}

UNSEEN_LAW_WORDS: tuple[str, ...] = (
    "certiorari", "estoppel", "subpoena", "probate", "affidavit", "plaintiff",
    "tort", "statute", "injunction", "easement", "bailiff", "remand",
    "demurrer", "deposition", "mandamus", "indictment",
)

DRY_PROSE_ORDER_SCENARIOS: list[tuple[str, str, int, int, int, int, str]] = [
    ("astronomy", "botany", 0, 1, 0, 1, "ring"),
    ("acoustics", "maritime", 0, 1, 0, 1, "current"),
]

# 16 unique confirmatory held-out order scenarios strictly inside CONF_HELD_OUT_PROSE_PASSAGES!
CONF_PROSE_ORDER_SCENARIOS: list[tuple[str, str, int, int, int, int, str]] = [
    ("astronomy", "botany", 0, 3, 0, 1, "ring"),
    ("astronomy", "acoustics", 0, 3, 0, 2, "pulse"),
    ("astronomy", "maritime", 0, 3, 1, 2, "drift"),
    ("botany", "acoustics", 0, 3, 1, 3, "ring"),
    ("botany", "maritime", 0, 3, 2, 3, "drift"),
    ("acoustics", "maritime", 0, 3, 0, 3, "current"),
    ("astronomy", "botany", 1, 4, 0, 1, "drift"),
    ("astronomy", "acoustics", 1, 4, 0, 2, "wave"),
    ("astronomy", "maritime", 1, 4, 1, 2, "current"),
    ("botany", "acoustics", 1, 4, 1, 3, "pulse"),
    ("botany", "maritime", 1, 4, 2, 3, "current"),
    ("acoustics", "maritime", 1, 4, 0, 3, "wave"),
    ("astronomy", "botany", 2, 5, 0, 1, "pulse"),
    ("astronomy", "acoustics", 2, 5, 0, 2, "drift"),
    ("botany", "maritime", 2, 5, 1, 3, "ring"),
    ("acoustics", "maritime", 2, 5, 2, 3, "drift"),
]

DRY_PROSE_DONOR_SCENARIOS: list[tuple[tuple[int, int, int, int], tuple[int, int, int, int], int, int, str]] = [
    ((0, 0, 0, 0), (1, 1, 1, 1), 0, 1, "current"),
    ((1, 0, 1, 0), (0, 1, 0, 1), 0, 1, "drift"),
]

# 16 COMPLETELY UNIQUE UNORDERED confirmatory donor narrative pairs strictly inside CONF_HELD_OUT_PROSE_PASSAGES!
CONF_PROSE_DONOR_SCENARIOS: list[tuple[tuple[int, int, int, int], tuple[int, int, int, int], int, int, str]] = [
    ((0, 0, 0, 0), (3, 3, 3, 3), 0, 1, "current"),
    ((1, 1, 1, 1), (4, 4, 4, 4), 0, 2, "drift"),
    ((2, 2, 2, 2), (5, 5, 5, 5), 1, 2, "ring"),
    ((0, 1, 2, 3), (3, 4, 5, 0), 1, 3, "pulse"),
    ((1, 2, 3, 4), (4, 5, 0, 1), 2, 3, "wave"),
    ((2, 3, 4, 5), (5, 0, 1, 2), 0, 3, "current"),
    ((0, 2, 4, 1), (3, 5, 1, 4), 0, 1, "drift"),
    ((1, 3, 5, 2), (4, 0, 2, 5), 0, 2, "ring"),
    ((2, 4, 0, 3), (5, 1, 3, 0), 1, 2, "pulse"),
    ((0, 1, 4, 5), (2, 3, 0, 1), 1, 3, "wave"),
    ((1, 2, 5, 0), (3, 4, 1, 2), 2, 3, "current"),
    ((2, 3, 0, 1), (4, 5, 2, 3), 0, 3, "drift"),
    ((0, 3, 1, 4), (5, 2, 4, 1), 0, 1, "ring"),
    ((1, 4, 2, 5), (0, 3, 5, 2), 0, 2, "pulse"),
    ((2, 5, 3, 0), (1, 4, 0, 3), 1, 3, "wave"),
    ((3, 0, 4, 1), (2, 5, 1, 4), 2, 3, "current"),
]


def _tokenize_content(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+", text.lower()) if (len(w) >= 3 and w not in _STOPWORDS)]


def _canonicalize_evec_signs(U: np.ndarray) -> np.ndarray:
    out = U.copy()
    for c in range(out.shape[1]):
        col = out[:, c]
        best_i = 0
        best_v = -1.0
        for i, val in enumerate(col):
            av = abs(float(val))
            if av > best_v:
                best_v = av
                best_i = i
        if col[best_i] < 0.0:
            out[:, c] = -col
    return out


def build_train_only_prose_manifold(*, dim: int = 12) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    """
    Fit pure-NumPy analytical 5-step normalized lexical diffusion map (`S = D^{-1/2} C D^{-1/2}`,
    `U_k = u_k * lambda_k^5`) STRICTLY on `TRAIN_PROSE_DOCS` into the first `dim - 1` coordinates,
    reserving axis `e_oov = e_{dim-1}` for the orthogonal unseen-domain OOV probe protocol.
    Fail-closed verifies 4-way sentence disjointness (TRAIN / DRY / HISTORICAL_DEV / CONF),
    0% unseen-law vocabulary leakage, 16 unique retained-token confirmatory order scenarios,
    16 unique UNORDERED retained-token confirmatory donor pairs, and non-identical domain
    embedding singular-value spectra (`min_cross_domain_embedding_sv_diff > 1e-2`).
    """
    train_sents = {s.strip().lower() for ps in TRAIN_PROSE_DOCS.values() for s in ps}
    dry_sents = {s.strip().lower() for ps in DRY_HELD_OUT_PROSE_PASSAGES.values() for s in ps}
    hist_sents = {s.strip().lower() for s in HISTORICAL_DEV_PROSE_SENTENCES}
    conf_sents = {s.strip().lower() for ps in CONF_HELD_OUT_PROSE_PASSAGES.values() for s in ps}
    split_sent_pairs = (
        ("train", "dry", train_sents, dry_sents),
        ("train", "hist", train_sents, hist_sents),
        ("train", "conf", train_sents, conf_sents),
        ("dry", "hist", dry_sents, hist_sents),
        ("dry", "conf", dry_sents, conf_sents),
        ("hist", "conf", hist_sents, conf_sents),
    )
    for n1, n2, s1, s2 in split_sent_pairs:
        _check(not (s1 & s2), f"Prose sentence overlap detected between {n1} and {n2} splits!")

    docs: list[list[str]] = []
    vocab_set: set[str] = set()
    for ps in TRAIN_PROSE_DOCS.values():
        for p in ps:
            toks = _tokenize_content(p)
            docs.append(toks)
            vocab_set.update(toks)

    dry_vocab = {w for ps in DRY_HELD_OUT_PROSE_PASSAGES.values() for p in ps for w in _tokenize_content(p)}
    hist_vocab = {w for p in HISTORICAL_DEV_PROSE_SENTENCES for w in _tokenize_content(p)}
    conf_vocab = {w for ps in CONF_HELD_OUT_PROSE_PASSAGES.values() for p in ps for w in _tokenize_content(p)}
    all_prose_vocab = vocab_set | dry_vocab | hist_vocab | conf_vocab
    unseen_leak = [w for w in UNSEEN_LAW_WORDS if w in all_prose_vocab]
    _check(not unseen_leak, f"Unseen legal words leaked into prose splits (4-vocab check): {unseen_leak}")

    # Fail-closed uniqueness on ACTUAL retained-token narratives for BOTH order & donor confirmatory plans!
    _check(len(CONF_PROSE_ORDER_SCENARIOS) == 16, "Expected 16 confirmatory prose order scenarios")
    _check(len(CONF_PROSE_DONOR_SCENARIOS) == 16, "Expected 16 confirmatory prose donor scenarios")

    def _ret_toks(text: str) -> tuple[str, ...]:
        return tuple(w for w in _tokenize_content(text) if w in vocab_set)

    # Verify all 6 pairwise retained-token sentence intersections are ALSO empty (R4-P1-1)!
    train_ret = {_ret_toks(s) for ps in TRAIN_PROSE_DOCS.values() for s in ps}
    dry_ret = {_ret_toks(s) for ps in DRY_HELD_OUT_PROSE_PASSAGES.values() for s in ps}
    hist_ret = {_ret_toks(s) for s in HISTORICAL_DEV_PROSE_SENTENCES}
    conf_ret = {_ret_toks(s) for ps in CONF_HELD_OUT_PROSE_PASSAGES.values() for s in ps}
    for n1, n2, r1, r2 in (
        ("train", "dry", train_ret, dry_ret),
        ("train", "hist", train_ret, hist_ret),
        ("train", "conf", train_ret, conf_ret),
        ("dry", "hist", dry_ret, hist_ret),
        ("dry", "conf", dry_ret, conf_ret),
        ("hist", "conf", hist_ret, conf_ret),
    ):
        _check(not (r1 & r2), f"Retained-token sentence overlap detected between {n1} and {n2} splits!")

    order_sigs = set()
    for da, db, i1, i2, b1, b2, pw in CONF_PROSE_ORDER_SCENARIOS:
        _check(i1 != i2 and b1 != b2, f"Order scenario repeats sentence/bridge index: {(da, db, i1, i2, b1, b2)}")
        sig = (
            da, db,
            _ret_toks(CONF_HELD_OUT_PROSE_PASSAGES[da][i1]),
            _ret_toks(CONF_HELD_OUT_PROSE_PASSAGES[db][i1]),
            _ret_toks(CONF_HELD_OUT_PROSE_PASSAGES[da][i2]),
            _ret_toks(CONF_HELD_OUT_PROSE_PASSAGES[db][i2]),
        )
        order_sigs.add(sig)
    _check(len(order_sigs) == 16, f"Confirmatory order retained-token narratives not unique: {len(order_sigs)}/16")

    doms4 = ("astronomy", "botany", "acoustics", "maritime")
    donor_unordered_sigs = set()
    for r1t, r2t, b1, b2, pw in CONF_PROSE_DONOR_SCENARIOS:
        for d_i in range(4):
            _check(r1t[d_i] != r2t[d_i], f"Donor scenario repeats sentence across rep1/rep2: {r1t} vs {r2t}")
        _check(b1 != b2, "Donor scenario repeats bridge across rep1/rep2")
        s1 = tuple(_ret_toks(CONF_HELD_OUT_PROSE_PASSAGES[doms4[d_i]][r1t[d_i]]) for d_i in range(4))
        s2 = tuple(_ret_toks(CONF_HELD_OUT_PROSE_PASSAGES[doms4[d_i]][r2t[d_i]]) for d_i in range(4))
        donor_unordered_sigs.add(frozenset((s1, s2)))
    _check(
        len(donor_unordered_sigs) == 16,
        f"Confirmatory donor UNORDERED retained-token narrative pairs not unique: {len(donor_unordered_sigs)}/16",
    )

    vocab = sorted(vocab_set)
    w2i = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    cooc = np.zeros((V, V), dtype=np.float64)
    win = 8
    for toks in docs:
        for i, wi in enumerate(toks):
            ii = w2i[wi]
            for j in range(max(0, i - win), min(len(toks), i + win + 1)):
                if i == j:
                    continue
                jj = w2i[toks[j]]
                cooc[ii, jj] += 1.0 + 0.5 / float(abs(i - j))
    cooc = 0.5 * (cooc + cooc.T)
    deg = np.sum(cooc, axis=1)
    inv_sq = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    S_norm = (cooc * inv_sq[:, None]) * inv_sq[None, :]

    dim_sem = dim - 1
    evals, evecs = np.linalg.eigh(S_norm)
    pos_order = np.argsort(evals)[::-1]
    pos_vals = np.maximum(evals[pos_order], 0.0)
    d_eff = min(dim_sem, int(np.sum(pos_vals > 1e-6)))
    top_idx = pos_order[:d_eff]
    lam = np.maximum(evals[top_idx], 1e-12)
    U_canon = _canonicalize_evec_signs(evecs[:, top_idx])
    U = U_canon * (lam ** 5.0)[None, :]
    E = np.ascontiguousarray(np.zeros((V, dim), dtype=np.float64))
    E[:, :d_eff] = _unit_rows(U)
    word_vecs = {w: E[w2i[w]].copy() for w in vocab}
    emb_sha256 = _sha256_bytes(E.tobytes())

    e_oov = np.zeros(dim, dtype=np.float64)
    e_oov[dim - 1] = 1.0
    max_oov_cos = max(abs(float(np.dot(e_oov, v))) for v in word_vecs.values())
    _check(max_oov_cos < 1e-14, f"OOV axis not orthogonal to train vocab: {max_oov_cos:.3e}")

    dom_stats: dict[str, Any] = {}
    dom_svals: dict[str, np.ndarray] = {}
    for dom in doms4:
        dtoks = sorted({w for p in TRAIN_PROSE_DOCS[dom] for w in _tokenize_content(p)})
        M_d = np.stack([word_vecs[w] for w in dtoks])
        sv = np.linalg.svd(M_d, compute_uv=False)
        dom_svals[dom] = sv
        eff_rank = float((np.sum(sv ** 2) ** 2) / max(float(np.sum(sv ** 4)), 1e-30))
        G_d = M_d @ M_d.T
        off = G_d[~np.eye(len(dtoks), dtype=bool)]
        dom_stats[dom] = {
            "n_content_words": len(dtoks),
            "numerical_rank_gt_1e3": int(np.sum(sv > 1e-3)),
            "effective_pr_rank": round(eff_rank, 4),
            "within_cos_mean": round(float(np.mean(off)), 4),
        }
    min_spec_diff = float("inf")
    dnames = list(dom_svals.keys())
    for i in range(len(dnames)):
        for j in range(i + 1, len(dnames)):
            s1, s2 = dom_svals[dnames[i]], dom_svals[dnames[j]]
            k = min(len(s1), len(s2))
            min_spec_diff = min(min_spec_diff, float(np.linalg.norm(s1[:k] - s2[:k])))
    _check(min_spec_diff > 1e-2, f"Domain embedding singular-value spectra look identical: {min_spec_diff:.4e}")

    for sc_list in (DRY_PROSE_ORDER_SCENARIOS, CONF_PROSE_ORDER_SCENARIOS):
        for *_, pw in sc_list:
            _check(pw in word_vecs, f"Order probe word '{pw}' missing from train vocab")
    for sc_list in (DRY_PROSE_DONOR_SCENARIOS, CONF_PROSE_DONOR_SCENARIOS):
        for *_, pw in sc_list:
            _check(pw in word_vecs, f"Donor probe word '{pw}' missing from train vocab")

    train_hash = _sha256_bytes(json.dumps(TRAIN_PROSE_DOCS, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    dry_hash = _sha256_bytes(json.dumps(DRY_HELD_OUT_PROSE_PASSAGES, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    hist_hash = _sha256_bytes(json.dumps(list(HISTORICAL_DEV_PROSE_SENTENCES), separators=(",", ":")).encode("utf-8"))
    h18 = HISTORICAL_DEV_PROSE_SENTENCES[:18]
    hist_v2_18sent_hash = _sha256_bytes(
        json.dumps(
            {
                "astronomy": list(h18[0:4]),
                "botany": list(h18[4:8]),
                "acoustics": list(h18[8:12]),
                "maritime": list(h18[12:16]),
                "bridge": list(h18[16:18]),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    conf_hash = _sha256_bytes(json.dumps(CONF_HELD_OUT_PROSE_PASSAGES, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return word_vecs, e_oov, {
        "embedding_algorithm": "normalized_lexical_diffusion_t5",
        "embedding_matrix_sha256": emb_sha256,
        "vocab_size": V,
        "spectral_dim": dim,
        "semantic_subspace_dim": d_eff,
        "oov_axis_index": dim - 1,
        "max_oov_train_cosine": float(max_oov_cos),
        "unseen_law_oov_rate": 1.0,
        "unseen_law_vocab_leaks_all_4_splits": 0,
        "train_dry_sentence_overlap": 0,
        "train_hist_sentence_overlap": 0,
        "train_conf_sentence_overlap": 0,
        "dry_hist_sentence_overlap": 0,
        "dry_conf_sentence_overlap": 0,
        "historical_dev_conf_sentence_overlap": 0,
        "all_6_split_pairs_retained_token_overlap": 0,
        "conf_unique_order_narratives": 16,
        "conf_unique_unordered_donor_pairs": 16,
        "min_cross_domain_embedding_sv_diff": round(min_spec_diff, 4),
        "domain_stats": dom_stats,
        "train_corpus_sha256": train_hash,
        "dry_corpus_sha256": dry_hash,
        "historical_dev_exclusion_sha256": hist_hash,
        "historical_v2_18sent_sha256": hist_v2_18sent_hash,
        "historical_custody_scope": (
            "First 18 entries reconstruct the exact archived v2 dry-run test corpus digest "
            "(011002Z receipt, 9f149bd7572f5ce7701c348222c1fa297c1e8bc61b6d741dcad418e663528a9c; "
            "note v1 used templated vocab lists with digest cb4ca528...). Remaining 8 entries "
            "archive earlier uncommitted dev drafts. Exact pre-edit v2.1/v3 intermediate dicts are "
            "not exhaustively reconstructable from receipts alone; CONF_HELD_OUT_PROSE_PASSAGES (28 "
            "sentences) has never been evaluated experimentally prior to locked confirmatory execution."
        ),
        "conf_corpus_sha256": conf_hash,
    }


def run_family3(seeds: Sequence[int], *, split: str = "dry") -> dict[str, Any]:
    _check(split in ("dry", "confirmatory"), f"Invalid Family 3 split '{split}'")
    t0 = time.perf_counter()
    word_vecs, e_oov, prose_meta = build_train_only_prose_manifold(dim=12)
    passages = CONF_HELD_OUT_PROSE_PASSAGES if split == "confirmatory" else DRY_HELD_OUT_PROSE_PASSAGES
    order_plan = CONF_PROSE_ORDER_SCENARIOS if split == "confirmatory" else DRY_PROSE_ORDER_SCENARIOS
    donor_plan = CONF_PROSE_DONOR_SCENARIOS if split == "confirmatory" else DRY_PROSE_DONOR_SCENARIOS
    _check(len(seeds) <= len(order_plan) and len(seeds) <= len(donor_plan), "More F3 seeds than unique scenarios!")

    cfg_live = LivingSensorConfig()
    cfg_sym_only = LivingSensorConfig(living_k=True, living_a=False)
    cfg_froz_dorm = LivingSensorConfig(living_k=False, living_a=False)

    def _encode_text(text: str) -> tuple[list[np.ndarray], dict[str, int]]:
        vecs: list[np.ndarray] = []
        n_oov = 0
        for w in _tokenize_content(text):
            if w in word_vecs:
                vecs.append(word_vecs[w])
            else:
                n_oov += 1
        return vecs, {"retained": len(vecs), "oov_skipped": n_oov}

    order_rows: list[dict[str, Any]] = []
    donor_rows: list[dict[str, Any]] = []
    domain_names = ("astronomy", "botany", "acoustics", "maritime")
    birth_max_tangents: list[float] = []
    max_p_hist_order_gap = 0.0
    max_p_hist_donor_gap = 0.0
    max_trans_z_gap = 0.0
    max_null_diff = 0.0

    for s_idx, seed in enumerate(seeds):
        Z0, K0, _, rng, birth_tang = _make_birth_world(seed, N=24, D=12)
        birth_max_tangents.append(birth_tang)
        dom_a, dom_b, idx1, idx2, br1_i, br2_i, probe_word = order_plan[s_idx]

        va1, tok_a1 = _encode_text(passages[dom_a][idx1])
        vb1, tok_b1 = _encode_text(passages[dom_b][idx1])
        va2, tok_a2 = _encode_text(passages[dom_a][idx2])
        vb2, tok_b2 = _encode_text(passages[dom_b][idx2])
        vbr1, tok_br1 = _encode_text(passages["bridge"][br1_i])
        vbr2, tok_br2 = _encode_text(passages["bridge"][br2_i])

        q_word_vec = word_vecs[probe_word]
        unseen_word = UNSEEN_LAW_WORDS[s_idx % len(UNSEEN_LAW_WORDS)]
        _check(unseen_word not in word_vecs, "Unseen legal probe word must be OOV!")
        q_unseen_vec = e_oov.copy()

        # Both independent chance null AND exact shared-order permutation controls in F3 (R4-P1-2)!
        bag_o1 = va1 + vb1
        bag_o2 = va2 + vb2
        idx_o1a = _sattolo_derangement(list(range(len(bag_o1))), rng)
        idx_o1b = _sattolo_derangement(list(range(len(bag_o1))), rng)
        idx_o2a = _sattolo_derangement(list(range(len(bag_o2))), rng)
        idx_o2b = _sattolo_derangement(list(range(len(bag_o2))), rng)
        perm_1a = [bag_o1[i] for i in idx_o1a]
        perm_1b = [bag_o1[i] for i in idx_o1b]
        perm_2a = [bag_o2[i] for i in idx_o2a]
        perm_2b = [bag_o2[i] for i in idx_o2b]
        idx_sh_2a = _shared_order_permutation_indices(len(bag_o2), idx_o1a)
        idx_sh_2b = _shared_order_permutation_indices(len(bag_o2), idx_o1b)
        perm_sh_2a = [bag_o2[i] for i in idx_sh_2a]
        perm_sh_2b = [bag_o2[i] for i in idx_sh_2b]

        def _prose_evolve(cfg, k_c, h_vecs, br_vecs, *, spi: int = 2):
            m = LivingZeroNNPerturbationSensor(Z0, k_c, config=cfg)
            m.stream_sequence(h_vecs, steps_per_item=spi, dt=0.1)
            m.stream_sequence(br_vecs, steps_per_item=2, dt=0.1)
            return m

        m_ab1 = _prose_evolve(cfg_live, K0, va1 + vb1, vbr1, spi=2)
        m_ba1 = _prose_evolve(cfg_live, K0, vb1 + va1, vbr1, spi=2)
        m_ab2 = _prose_evolve(cfg_live, K0, va2 + vb2, vbr2, spi=2)
        m_ba2 = _prose_evolve(cfg_live, K0, vb2 + va2, vbr2, spi=2)

        s_p_hist_order_gap = 0.0
        s_ord_trans_z_gap = 0.0
        for ma, mb in ((m_ab1, m_ba1), (m_ab2, m_ba2)):
            pg = float(np.linalg.norm(ma.P_hist - mb.P_hist, ord="fro"))
            s_p_hist_order_gap = max(s_p_hist_order_gap, pg)
            max_p_hist_order_gap = max(max_p_hist_order_gap, pg)
            _check(pg < 1e-11, f"F3 order P_hist commutativity violation: {pg:.3e}")
        P_ord_1 = 0.5 * (m_ab1.P_hist + m_ba1.P_hist)
        P_ord_2 = 0.5 * (m_ab2.P_hist + m_ba2.P_hist)

        k_tgt = 0.5 * (float(np.linalg.norm(m_ab1.K, "fro")) + float(np.linalg.norm(m_ba1.K, "fro")))
        K_norm_matched = K0 * (k_tgt / max(float(np.linalg.norm(K0, "fro")), 1e-12))

        p_ab1 = _probe_paired_checked(m_ab1, q_word_vec, dt=0.1, n_steps=80)
        p_ba1 = _probe_paired_checked(m_ba1, q_word_vec, dt=0.1, n_steps=80)
        p_ab2 = _probe_paired_checked(m_ab2, q_word_vec, dt=0.1, n_steps=80)
        p_ba2 = _probe_paired_checked(m_ba2, q_word_vec, dt=0.1, n_steps=80)
        lean_audits_o = [ms.verify_onset_lean_reference_bound(q_word_vec, dt=0.1) for ms in (m_ab1, m_ba1, m_ab2, m_ba2)]

        cold_m = LivingZeroNNPerturbationSensor(Z0, K0, config=cfg_live)
        r_cold = _probe_checked(cold_m, q_word_vec, dt=0.1, n_steps=80)
        r_unseen = _probe_checked(m_ab1, q_unseen_vec, dt=0.1, n_steps=80)

        def _pack_po(rs, extra=None, ref_audits=None):
            vf = [bool(r.onset_raw_token.valid) for r in rs]
            sc = _score_order_pair(
                rs[0].bivector_integral, rs[1].bivector_integral, rs[2].bivector_integral, rs[3].bivector_integral,
                valid_flags=vf,
            )
            onset = _onset_stats_record(rs, q_word_vec, lean_ref_audits=ref_audits)
            g_ab = _pack_gate_obs(rs[0])
            g_ba = _pack_gate_obs(rs[1])
            rec = {
                **sc,
                "gate_ab": g_ab,
                "gate_ba": g_ba,
                "matrix_gate_ab": g_ab["matrix_gate_open"],
                "matrix_gate_ba": g_ba["matrix_gate_open"],
                "cue_response_gate_ab": g_ab["cue_response_gate_open"],
                "cue_response_gate_ba": g_ba["cue_response_gate_open"],
                "cue_power_gate_ab": g_ab["cue_power_gate_open"],
                "cue_power_gate_ba": g_ba["cue_power_gate_open"],
                "onset": onset,
            }
            if extra:
                rec.update(extra)
            return rec

        g_cold_p = _pack_gate_obs(r_cold)
        g_unseen_p = _pack_gate_obs(r_unseen)
        o_arms: dict[str, Any] = {}
        o_arms["living_frontier_ro"] = _pack_po(
            [p_ab1.frontier, p_ba1.frontier, p_ab2.frontier, p_ba2.frontier],
            extra={
                "cold_gate_obs": g_cold_p,
                "unseen_gate_obs": g_unseen_p,
                "cold_matrix_gate": g_cold_p["matrix_gate_open"],
                "cold_cue_response_gate": g_cold_p["cue_response_gate_open"],
                "unseen_matrix_gate": g_unseen_p["matrix_gate_open"],
                "unseen_cue_response_gate": g_unseen_p["cue_response_gate_open"],
                "unseen_phi_burg": float(r_unseen.burg_familiarity),
            },
            ref_audits=lean_audits_o,
        )
        o_arms["living_flat_matched_ro"] = _pack_po(
            [p_ab1.flat_gain_matched, p_ba1.flat_gain_matched, p_ab2.flat_gain_matched, p_ba2.flat_gain_matched]
        )
        o_arms["static_full_Z"] = _score_order_pair(m_ab1.Z, m_ba1.Z, m_ab2.Z, m_ba2.Z)
        o_arms["static_gram_ZZt"] = _score_order_pair(m_ab1.Z @ m_ab1.Z.T, m_ba1.Z @ m_ba1.Z.T, m_ab2.Z @ m_ab2.Z.T, m_ba2.Z @ m_ba2.Z.T)
        o_arms["static_pull_q"] = _score_order_pair(
            m_ab1.static_endpoint_readout(q_word_vec),
            m_ba1.static_endpoint_readout(q_word_vec),
            m_ab2.static_endpoint_readout(q_word_vec),
            m_ba2.static_endpoint_readout(q_word_vec),
        )

        for tm in ("KA_only", "K_only", "A_only", "trace_only", "matched_null"):
            tr_o = []
            for ms, pc in ((m_ab1, P_ord_1), (m_ba1, P_ord_1), (m_ab2, P_ord_2), (m_ba2, P_ord_2)):
                t_s, zg, pg = _make_isolated_transplant(ms, Z_ref=Z0, K_ref=K0, P_hist_canon=pc, mode=tm)
                s_ord_trans_z_gap = max(s_ord_trans_z_gap, zg)
                s_p_hist_order_gap = max(s_p_hist_order_gap, pg)
                max_trans_z_gap = max(max_trans_z_gap, zg)
                max_p_hist_order_gap = max(max_p_hist_order_gap, pg)
                tr_o.append(_probe_checked(t_s, q_word_vec, dt=0.1, n_steps=80))
            pk = _pack_po(tr_o)
            if tm == "matched_null":
                max_null_diff = max(max_null_diff, float(pk["diff_norm"]))
            o_arms[f"trans_{tm}"] = pk

        for cname, cfg_c, k_c, seq_set in (
            ("dyn_sym_clr_only", cfg_sym_only, K0, ((va1 + vb1, vbr1), (vb1 + va1, vbr1), (va2 + vb2, vbr2), (vb2 + va2, vbr2))),
            ("frozen_dormant_K", cfg_froz_dorm, K0, ((va1 + vb1, vbr1), (vb1 + va1, vbr1), (va2 + vb2, vbr2), (vb2 + va2, vbr2))),
            ("frozen_norm_matched_K", cfg_froz_dorm, K_norm_matched, ((va1 + vb1, vbr1), (vb1 + va1, vbr1), (va2 + vb2, vbr2), (vb2 + va2, vbr2))),
            ("permuted_chance_null", cfg_live, K0, ((perm_1a, vbr1), (perm_1b, vbr1), (perm_2a, vbr2), (perm_2b, vbr2))),
            ("permuted_shared_order", cfg_live, K0, ((perm_1a, vbr1), (perm_1b, vbr1), (perm_sh_2a, vbr2), (perm_sh_2b, vbr2))),
        ):
            rs_c = [_probe_checked(_prose_evolve(cfg_c, k_c, h, b, spi=2), q_word_vec, dt=0.1, n_steps=80) for h, b in seq_set]
            o_arms[cname] = _pack_po(rs_c)

        order_rows.append({
            "seed": int(seed),
            "split": split,
            "birth_endogenous_tangent": float(birth_tang),
            "max_transplant_z_gap": float(s_ord_trans_z_gap),
            "max_p_hist_order_gap": float(s_p_hist_order_gap),
            "pair": f"{dom_a}_vs_{dom_b}",
            "sentence_indices": {"rep1": int(idx1), "rep2": int(idx2), "bridge1": int(br1_i), "bridge2": int(br2_i)},
            "probe_word": probe_word,
            "unseen_oov_word": unseen_word,
            "per_stream_tokens": {
                "rep1_dom_a": tok_a1,
                "rep1_dom_b": tok_b1,
                "rep2_dom_a": tok_a2,
                "rep2_dom_b": tok_b2,
                "bridge1": tok_br1,
                "bridge2": tok_br2,
            },
            "arms": o_arms,
        })

        # 3B: Held-Out Natural-Language Prose 4-Way Relational Donors (16 UNIQUE UNORDERED narrative pairs!)
        r1_tup, r2_tup, db1_i, db2_i, dp_word = donor_plan[s_idx]
        d_enc_1 = [_encode_text(passages[dom][r1_tup[di]]) for di, dom in enumerate(domain_names)]
        d_enc_2 = [_encode_text(passages[dom][r2_tup[di]]) for di, dom in enumerate(domain_names)]
        d_sents_1 = [x[0] for x in d_enc_1]
        d_sents_2 = [x[0] for x in d_enc_2]
        vbr_d1, tok_dbr1 = _encode_text(passages["bridge"][db1_i])
        vbr_d2, tok_dbr2 = _encode_text(passages["bridge"][db2_i])

        def _prose_donors(sl):
            a, b, c, d = sl
            return [a + b + c + d, a + c + b + d, a + d + b + c, b + a + d + c]

        pd1 = _prose_donors(d_sents_1)
        pd2 = _prose_donors(d_sents_2)
        pdp1 = [_sattolo_derangement(seq, rng) for seq in pd1]
        pdp2 = [_sattolo_derangement(seq, rng) for seq in pd2]
        q_don_w = word_vecs[dp_word]

        m1_d, m2_d = [], []
        for di in range(4):
            m1_d.append(_prose_evolve(cfg_live, K0, pd1[di], vbr_d1, spi=1))
            m2_d.append(_prose_evolve(cfg_live, K0, pd2[di], vbr_d2, spi=1))

        s_p_hist_donor_gap = 0.0
        s_don_trans_z_gap = 0.0
        for rep_list in (m1_d, m2_d):
            for i in range(4):
                for j in range(i + 1, 4):
                    pg = float(np.linalg.norm(rep_list[i].P_hist - rep_list[j].P_hist, ord="fro"))
                    s_p_hist_donor_gap = max(s_p_hist_donor_gap, pg)
                    max_p_hist_donor_gap = max(max_p_hist_donor_gap, pg)
                    _check(pg < 1e-11, f"Prose donor P_hist mismatch {pg:.3e}")
        P_don_1 = sum(m.P_hist for m in m1_d) / 4.0
        P_don_2 = sum(m.P_hist for m in m2_d) / 4.0

        k_dtgt = float(np.mean([float(np.linalg.norm(m.K, "fro")) for m in m1_d]))
        K_dnorm = K0 * (k_dtgt / max(float(np.linalg.norm(K0, "fro")), 1e-12))

        def _score_pd(aid: int, r1s, r2s, *, is_skew: bool, v1=None, v2=None):
            return _score_4way_donor_unified(
                r1s,
                r2s,
                rel_noise_std=0.10,
                abs_noise_frob=0.01,
                rng_rel=np.random.default_rng(int(seed) * 131 + aid * 2),
                rng_abs=np.random.default_rng(int(seed) * 131 + aid * 2 + 1),
                is_skew_matrix=is_skew,
                valid_1=v1,
                valid_2=v2,
            )

        pp1 = [_probe_paired_checked(m, q_don_w, dt=0.1, n_steps=80) for m in m1_d]
        pp2 = [_probe_paired_checked(m, q_don_w, dt=0.1, n_steps=80) for m in m2_d]
        v1_df = [bool(x.frontier.onset_raw_token.valid) for x in pp1]
        v2_df = [bool(x.frontier.onset_raw_token.valid) for x in pp2]

        d_arms: dict[str, Any] = {}
        d_arms["living_frontier_ro"] = _score_pd(1, [x.frontier.bivector_integral for x in pp1], [x.frontier.bivector_integral for x in pp2], is_skew=True, v1=v1_df, v2=v2_df)
        d_arms["living_flat_matched_ro"] = _score_pd(2, [x.flat_gain_matched.bivector_integral for x in pp1], [x.flat_gain_matched.bivector_integral for x in pp2], is_skew=True, v1=v1_df, v2=v2_df)
        d_arms["static_full_Z"] = _score_pd(3, [m.Z.copy() for m in m1_d], [m.Z.copy() for m in m2_d], is_skew=False)
        d_arms["static_gram_ZZt"] = _score_pd(4, [m.Z @ m.Z.T for m in m1_d], [m.Z @ m.Z.T for m in m2_d], is_skew=False)
        d_arms["static_pull_q"] = _score_pd(5, [m.static_endpoint_readout(q_don_w) for m in m1_d], [m.static_endpoint_readout(q_don_w) for m in m2_d], is_skew=False)

        for aid, tm in ((6, "KA_only"), (7, "K_only"), (8, "A_only"), (9, "trace_only"), (10, "matched_null")):
            tr_d1, tr_d2, vt1, vt2 = [], [], [], []
            for m1, m2 in zip(m1_d, m2_d):
                t1_s, zg1, pg1 = _make_isolated_transplant(m1, Z_ref=Z0, K_ref=K0, P_hist_canon=P_don_1, mode=tm)
                t2_s, zg2, pg2 = _make_isolated_transplant(m2, Z_ref=Z0, K_ref=K0, P_hist_canon=P_don_2, mode=tm)
                s_don_trans_z_gap = max(s_don_trans_z_gap, zg1, zg2)
                s_p_hist_donor_gap = max(s_p_hist_donor_gap, pg1, pg2)
                max_trans_z_gap = max(max_trans_z_gap, zg1, zg2)
                max_p_hist_donor_gap = max(max_p_hist_donor_gap, pg1, pg2)
                o1 = _probe_checked(t1_s, q_don_w, dt=0.1, n_steps=80)
                o2 = _probe_checked(t2_s, q_don_w, dt=0.1, n_steps=80)
                tr_d1.append(o1.bivector_integral); vt1.append(bool(o1.onset_raw_token.valid))
                tr_d2.append(o2.bivector_integral); vt2.append(bool(o2.onset_raw_token.valid))
            d_arms[f"trans_{tm}"] = _score_pd(aid, tr_d1, tr_d2, is_skew=True, v1=vt1, v2=vt2)

        for aid, cname, cfg_c, k_c, s1, s2 in (
            (11, "frozen_dormant_K", cfg_froz_dorm, K0, pd1, pd2),
            (12, "frozen_norm_matched_K", cfg_froz_dorm, K_dnorm, pd1, pd2),
            (13, "permuted_donor_chance_null", cfg_live, K0, pdp1, pdp2),
            (14, "dyn_sym_clr_only", cfg_sym_only, K0, pd1, pd2),
        ):
            r1s, r2s, vc1, vc2 = [], [], [], []
            for di in range(4):
                o1 = _probe_checked(_prose_evolve(cfg_c, k_c, s1[di], vbr_d1, spi=1), q_don_w, dt=0.1, n_steps=80)
                o2 = _probe_checked(_prose_evolve(cfg_c, k_c, s2[di], vbr_d2, spi=1), q_don_w, dt=0.1, n_steps=80)
                r1s.append(o1.bivector_integral); vc1.append(bool(o1.onset_raw_token.valid))
                r2s.append(o2.bivector_integral); vc2.append(bool(o2.onset_raw_token.valid))
            d_arms[cname] = _score_pd(aid, r1s, r2s, is_skew=True, v1=vc1, v2=vc2)

        donor_rows.append({
            "seed": int(seed),
            "split": split,
            "birth_endogenous_tangent": float(birth_tang),
            "max_transplant_z_gap": float(s_don_trans_z_gap),
            "max_p_hist_donor_gap": float(s_p_hist_donor_gap),
            "narrative_indices": {"rep1": [int(x) for x in r1_tup], "rep2": [int(x) for x in r2_tup], "bridge1": int(db1_i), "bridge2": int(db2_i)},
            "probe_word": dp_word,
            "per_stream_tokens": {
                "rep1": {domain_names[di]: d_enc_1[di][1] for di in range(4)},
                "rep2": {domain_names[di]: d_enc_2[di][1] for di in range(4)},
                "bridge1": tok_dbr1,
                "bridge2": tok_dbr2,
            },
            "arms": d_arms,
        })

    o_summary = _aggregate_f3_order_summary(order_rows)
    d_summary = _aggregate_f3_donor_summary(donor_rows)
    contrasts_f3 = _compute_f3_contrasts(order_rows, donor_rows)

    return {
        "split": split,
        "n_scenarios": len(seeds),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "birth_max_endogenous_tangent": float(max(birth_max_tangents)),
        "max_p_hist_order_gap": float(max_p_hist_order_gap),
        "max_p_hist_donor_gap": float(max_p_hist_donor_gap),
        "max_transplant_z_gap": float(max_trans_z_gap),
        "max_matched_null_diff_norm": float(max_null_diff),
        "prose_manifold_meta": prose_meta,
        "order_summary": o_summary,
        "donor_summary": d_summary,
        "paired_contrasts_holm": contrasts_f3,
        "per_scenario_order": order_rows,
        "per_scenario_donor": donor_rows,
    }


# ---------------------------------------------------------------------------
# Gram-Closed Physical-Realizability Validators & Canonical Verdict Engine (v7)
# ---------------------------------------------------------------------------


_F1_NON_GATE_ARMS = frozenset({"static_full_Z", "static_gram_ZZt", "static_pull_q", "living_cue_vec"})
_F3_ORDER_NON_GATE_ARMS = frozenset({"static_full_Z", "static_gram_ZZt", "static_pull_q"})
_KNOWN_ONSET_ABSTAIN_REASONS = frozenset({
    "BELOW_DOSE_FLOOR",
    "TOO_FEW_ELIGIBLE_SITES",
    "NO_SEPARATED_PAIRS",
    "LOW_PAIR_CONSENSUS",
    "NEGATIVE_SIGN_CONFLICT",
    "THIRD_SITE_RESIDUAL_EXCEEDED",
    "MISSING_THIRD_SITE_CV",
})
_EXACT_QUARTER_ACCS = (0.0, 0.25, 0.5, 0.75, 1.0)
_SHARED_ONSET_KEYS = (
    "n_total",
    "n_valid",
    "n_multiview_cv",
    "probe_onset_valid",
    "raw_cos_values",
    "median_raw_cos",
    "max_fitted_plane_ratio_residual",
    "max_heldout_third_site_err",
    "total_step_caps",
    "abstain_reasons",
)
_DERANGEMENTS_4: tuple[tuple[int, int, int, int], ...] = (
    (1, 0, 3, 2),
    (1, 2, 3, 0),
    (1, 3, 0, 2),
    (2, 0, 3, 1),
    (2, 3, 0, 1),
    (2, 3, 1, 0),
    (3, 0, 1, 2),
    (3, 2, 0, 1),
    (3, 2, 1, 0),
)


def _validate_gate_obs(
    tag: str,
    obs: Any,
    *,
    canonical_current_power: Optional[float] = None,
    canonical_cue_current_power: Optional[float] = None,
    gate_mass_min: float = 0.15,
    gate_power_ratio_min: float = 4.0,
    cue_exposure_min: float = 1.0,
    cue_mass_min: float = 0.05,
    t_probe: float = 8.0,
    max_cue_exposure: float = 96.0,
) -> Optional[str]:
    """
    Bidirectional threshold-safe canonical gate validator (R5–R13):
      - Under locked Burg gating (`S:1833`), invalid onset (`onset_valid=False`) forces exact zero readout.
      - Full overflow-safe Minkowski + Cauchy-Schwarz chain `0 <= P_cur <= M^2 <= T*P_noise` at tight `1e-13`
        slack, plus threshold-safe mass boundary consistency against `sqrt(P_cur)` and `sqrt(T*P_noise)`.
      - Exact zero-power laws & skew-symmetric contractions + joint trajectory variance contraction.
      - Physical exposure ceiling `0 <= cue_exposure_mass <= T * D = 96.0`.
      - Bidirectional gate Boolean reconstruction against BOTH reported AND canonical witness powers.
    """
    if not isinstance(obs, dict):
        return f"{tag}: gate_obs must be a dict"
    for bk in ("onset_valid", "matrix_gate_open", "cue_power_gate_open", "cue_response_gate_open"):
        if not _is_strict_bool(obs.get(bk)):
            return f"{tag}: {bk} must be strict bool"
    for rk in (
        "current_power", "noise_power", "power_noise_ratio", "transient_mass",
        "cue_current_power", "cue_noise_power", "cue_power_noise_ratio",
        "cue_transient_mass", "cue_exposure_mass",
    ):
        if not _is_strict_real(obs.get(rk)) or float(obs[rk]) < 0.0:
            return f"{tag}: {rk} must be finite non-negative real"

    ov = obs["onset_valid"]
    cp = float(obs["current_power"])
    npw = float(obs["noise_power"])
    rat = float(obs["power_noise_ratio"])
    mass = float(obs["transient_mass"])
    ccp = float(obs["cue_current_power"])
    cnp = float(obs["cue_noise_power"])
    crat = float(obs["cue_power_noise_ratio"])
    cmass = float(obs["cue_transient_mass"])
    cexp = float(obs["cue_exposure_mass"])

    # Guard against float64 intermediate overflow disabling Minkowski/Cauchy-Schwarz inequalities (R13-P1-5 sibling)!
    if not all(
        math.isfinite(x)
        for x in (
            mass * mass,
            t_probe * npw,
            cmass * cmass,
            t_probe * cnp,
            gate_power_ratio_min * npw,
            gate_power_ratio_min * cnp,
        )
    ):
        return f"{tag}: gate power or mass squared intermediate overflowed float64"

    # Under locked use_burg_gate=True (S:1833), invalid onset forces gate_scale == 0 -> exact zero readout (R8-P0-1)!
    if not ov and any(x != 0.0 for x in (cp, npw, mass, ccp, cnp, cmass)):
        return f"{tag}: invalid onset (onset_valid=False) requires exact zero power and mass under locked Burg gating"

    # Physical cue exposure upper bound: phi_burg <= 1, mean(dots^2) <= 1, D = 12, T = 8 => <= 96.0 (R7-P1-4 & R10-P1-5)!
    if cexp > max_cue_exposure * (1.0 + 1e-13):
        return f"{tag}: cue_exposure_mass ({cexp}) exceeds physical upper bound {max_cue_exposure}"

    # Exact zero-power implications (ZERO slack at 0.0 — blocks R6-P0-1 zero-noise/1e-16 attacks!)
    if npw == 0.0 and (mass != 0.0 or cp != 0.0):
        return f"{tag}: noise_power == 0 requires transient_mass == 0 and current_power == 0"
    if mass == 0.0 and cp != 0.0:
        return f"{tag}: transient_mass == 0 requires current_power == 0"
    if cnp == 0.0 and (cmass != 0.0 or ccp != 0.0):
        return f"{tag}: cue_noise_power == 0 requires cue_transient_mass == 0 and cue_current_power == 0"
    if cmass == 0.0 and ccp != 0.0:
        return f"{tag}: cue_transient_mass == 0 requires cue_current_power == 0"
    if cp == 0.0 and ccp != 0.0:
        return f"{tag}: current_power == 0 requires cue_current_power == 0"
    if npw == 0.0 and cnp != 0.0:
        return f"{tag}: noise_power == 0 requires cue_noise_power == 0"
    if mass == 0.0 and cmass != 0.0:
        return f"{tag}: transient_mass == 0 requires cue_transient_mass == 0"

    # Pure multiplicative chain (ZERO +1e-30 additive slack — R8-P0-1 & R10-P1-5): 0 <= P_cur <= M^2 <= T_probe * P_noise!
    cp_eff = cp if canonical_current_power is None else max(cp, canonical_current_power)
    ccp_eff = ccp if canonical_cue_current_power is None else max(ccp, canonical_cue_current_power)
    if cp_eff > (mass * mass) * (1.0 + 1e-13):
        return f"{tag}: current_power ({cp_eff}) exceeds transient_mass^2 ({mass * mass})"
    if (mass * mass) > (t_probe * npw) * (1.0 + 1e-13):
        return f"{tag}: transient_mass^2 ({mass * mass}) violates Cauchy-Schwarz bound T*noise_power ({t_probe * npw})"
    if ccp_eff > (cmass * cmass) * (1.0 + 1e-13):
        return f"{tag}: cue_current_power ({ccp_eff}) exceeds cue_transient_mass^2 ({cmass * cmass})"
    if (cmass * cmass) > (t_probe * cnp) * (1.0 + 1e-13):
        return f"{tag}: cue_transient_mass^2 ({cmass * cmass}) violates Cauchy-Schwarz bound T*cue_noise_power ({t_probe * cnp})"

    # Exact real skew-symmetric cue-to-matrix operator contraction (pure multiplicative — R10-P1-5): ||T q||^2 <= 0.5 ||T||_F^2!
    if ccp > 0.5 * cp * (1.0 + 1e-12):
        return f"{tag}: cue_current_power ({ccp}) exceeds skew-symmetric bound 0.5*current_power ({0.5 * cp})"
    if cnp > 0.5 * npw * (1.0 + 1e-12):
        return f"{tag}: cue_noise_power ({cnp}) exceeds skew-symmetric bound 0.5*noise_power ({0.5 * npw})"
    if cmass > (mass / math.sqrt(2.0)) * (1.0 + 1e-12):
        return f"{tag}: cue_transient_mass ({cmass}) exceeds skew-symmetric bound mass/sqrt(2) ({mass / math.sqrt(2.0)})"

    # Joint matrix/cue trajectory variance contraction: 0 <= T*cue_noise - cue_cur <= 0.5*(T*noise - cur) (R7-P1-1)!
    mat_var = max(0.0, t_probe * npw - cp)
    cue_var = max(0.0, t_probe * cnp - ccp)
    if cue_var > 0.5 * mat_var * (1.0 + 1e-10) + 1e-13 * t_probe * npw:
        return f"{tag}: joint matrix/cue trajectory variance violates skew contraction (T*cnp-ccp={cue_var:.3e} > 0.5*(T*npw-cp)={0.5*mat_var:.3e})"

    # Joint orthogonal-decomposition Minkowski mass bound (pure multiplicative — R9-P0-1 & R10-P1-5): M^2 >= P_cur - 2*P_cue + 2*M_cue^2!
    joint_mass_sq_lb = max(0.0, cp_eff - 2.0 * ccp_eff) + 2.0 * (cmass * cmass)
    if (not math.isfinite(joint_mass_sq_lb)) or (mass * mass) * (1.0 + 1e-13) < joint_mass_sq_lb:
        return f"{tag}: transient_mass^2 ({mass * mass}) violates joint Minkowski bound P_cur-2*P_cue+2*M_cue^2 ({joint_mass_sq_lb})"

    exp_rat = (cp / max(npw, 1e-30)) if npw > 1e-30 else 0.0
    if not _nested_close(rat, exp_rat, rel_tol=1e-9, abs_tol=1e-13):
        return f"{tag}: power_noise_ratio ({rat}) disagrees with current_power/noise_power ({exp_rat})"
    exp_crat = (ccp / max(cnp, 1e-30)) if cnp > 1e-30 else 0.0
    if not _nested_close(crat, exp_crat, rel_tol=1e-9, abs_tol=1e-13):
        return f"{tag}: cue_power_noise_ratio ({crat}) disagrees with cue_current_power/cue_noise_power ({exp_crat})"

    exp_mat = bool(ov and (mass >= gate_mass_min) and (cp > gate_power_ratio_min * max(0.0, npw)))
    exp_cpow = bool(ov and (cmass >= cue_mass_min) and (ccp > gate_power_ratio_min * max(0.0, cnp)))
    exp_cresp = bool(
        ov and (cexp >= cue_exposure_min) and (cmass >= cue_mass_min) and (ccp > gate_power_ratio_min * max(0.0, cnp))
    )

    # Threshold-safe mass bounds: max(sqrt(P_cur), sqrt(P_cur-2*P_cue+2*M_cue^2)) <= M <= sqrt(T*P_noise) (R8-P0-1 & R9-P0-1)!
    mass_lb = math.sqrt(max(0.0, cp_eff, joint_mass_sq_lb))
    mass_ub = math.sqrt(max(0.0, t_probe * npw))
    if (mass_lb >= gate_mass_min and mass < gate_mass_min) or (mass_ub < gate_mass_min and mass >= gate_mass_min):
        return f"{tag}: transient_mass ({mass}) crosses gate threshold {gate_mass_min} inconsistently with [lb={mass_lb}, ub={mass_ub}]"
    cmass_lb = math.sqrt(max(0.0, ccp_eff))
    cmass_ub = math.sqrt(max(0.0, t_probe * cnp))
    if (cmass_lb >= cue_mass_min and cmass < cue_mass_min) or (cmass_ub < cue_mass_min and cmass >= cue_mass_min):
        return f"{tag}: cue_transient_mass ({cmass}) crosses gate threshold {cue_mass_min} inconsistently with [sqrt(P_cue)={cmass_lb}, sqrt(T*P_cue_noise)={cmass_ub}]"

    # Bidirectional canonical power & gate boundary checks (blocks 1-ULP open AND closed flips — R7-P0-1)!
    if canonical_current_power is not None:
        if not _nested_close(cp, canonical_current_power, rel_tol=1e-13, abs_tol=0.0):
            return f"{tag}: current_power ({cp}) disagrees with canonical witness power ({canonical_current_power})"
        exp_mat_canon = bool(
            ov and (mass >= gate_mass_min) and (canonical_current_power > gate_power_ratio_min * max(0.0, npw))
        )
        if exp_mat != exp_mat_canon:
            return f"{tag}: matrix gate boundary mismatch between reported ({cp}) and canonical ({canonical_current_power}) current_power"
    if canonical_cue_current_power is not None:
        if not _nested_close(ccp, canonical_cue_current_power, rel_tol=1e-13, abs_tol=0.0):
            return f"{tag}: cue_current_power ({ccp}) disagrees with canonical living_cue_vec power ({canonical_cue_current_power})"
        exp_cpow_canon = bool(
            ov and (cmass >= cue_mass_min) and (canonical_cue_current_power > gate_power_ratio_min * max(0.0, cnp))
        )
        exp_cresp_canon = bool(ov and (cexp >= cue_exposure_min) and exp_cpow_canon)
        if exp_cpow != exp_cpow_canon or exp_cresp != exp_cresp_canon:
            return f"{tag}: cue gate boundary mismatch between reported ({ccp}) and canonical ({canonical_cue_current_power}) cue_current_power"

    if obs["matrix_gate_open"] != exp_mat:
        return f"{tag}: matrix_gate_open={obs['matrix_gate_open']} contradicts determinants (expected {exp_mat})"
    if obs["cue_power_gate_open"] != exp_cpow:
        return f"{tag}: cue_power_gate_open={obs['cue_power_gate_open']} contradicts determinants (expected {exp_cpow})"
    if obs["cue_response_gate_open"] != exp_cresp:
        return f"{tag}: cue_response_gate_open={obs['cue_response_gate_open']} contradicts determinants (expected {exp_cresp})"
    if obs["cue_response_gate_open"] and not obs["cue_power_gate_open"]:
        return f"{tag}: cue_response_gate_open implies cue_power_gate_open"
    return None


def _validate_order_arm_row(
    arm_name: str,
    rec: Any,
    *,
    expect_gates: bool,
    expect_cold_unseen: bool,
    expect_lean_ref: bool,
    is_f3: bool,
    n_steps: int = 80,
) -> tuple[Optional[str], Optional[dict[str, Any]]]:
    """
    Validate order arm directly from its exact 2-stage QR Euclidean coordinate witness
    (`order_coord_witness_4x4`, `R_ord[2:, :2] == 0.0`), full gate determinants, locked
    `require_third_site_cv=True` onset semantics, exact zero column on invalid onset, and
    0.0 bit-exact (`_strict_exact_equal`) 60-digit Decimal parity on ALL 12 derived order fields
    (v14, closes R13-P0-1, R13-P0-2, R13-P1-5 by construction).
    """
    if not isinstance(rec, dict):
        return f"{arm_name}: arm record is not a dict", None
    if not _is_strict_bool(rec.get("blind_sep")):
        return f"{arm_name}: blind_sep must be strict bool", None
    dv = rec.get("heldout_decision_vec")
    if not isinstance(dv, list) or len(dv) != 2 or not all(_is_strict_int(d) and d in (-2, -1, 0, 1) for d in dv):
        return f"{arm_name}: heldout_decision_vec must be 2-element list of strict ints in {{-2,-1,0,1}}", None
    d0, d1 = dv[0], dv[1]

    raw_R = rec.get("order_coord_witness_4x4")
    if not isinstance(raw_R, list) or len(raw_R) != 4:
        return f"{arm_name}: order_coord_witness_4x4 must be 4x4 list", None
    rows_R: list[list[float]] = []
    for row in raw_R:
        if not isinstance(row, list) or len(row) != 4 or any(not _is_strict_real(x) for x in row):
            return f"{arm_name}: invalid non-real entry in order_coord_witness_4x4", None
        rows_R.append([float(x) for x in row])
    R_ord = np.array(rows_R, dtype=np.float64)
    if float(np.max(np.abs(R_ord[2:, :2]))) != 0.0:
        return f"{arm_name}: order_coord_witness_4x4 rep1 columns must have exact zero entries in rows 2..3", None

    # Pre-derive exact canonical raw_norms_sq & Gram in 60-digit Decimal and verify finiteness + no underflow!
    co_pre = _canonical_order_metrics_from_witness(R_ord, (True, True, True, True))
    if any(not _is_strict_real(x) for x in co_pre["raw_norms_sq"]):
        return f"{arm_name}: order_coord_witness_4x4 squared norm overflowed float64", None
    if any(not _is_strict_real(x) for row_g in co_pre["order_diff_gram_4x4"] for x in row_g):
        return f"{arm_name}: order_coord_witness_4x4 Gram product overflowed float64", None
    # Reject nonzero witness columns whose serialized squared norm underflowed to float64 0.0 (closes R14-P0-3)!
    for p_u in range(4):
        if float(co_pre["raw_norms_sq"][p_u]) == 0.0 and float(np.max(np.abs(R_ord[:, p_u]))) != 0.0:
            return f"{arm_name}: witness column {p_u} is nonzero but squared norm underflowed to 0.0", None
    if float(co_pre["order_diff_gram_4x4"][1][1]) == 0.0 and not np.array_equal(R_ord[:, 0], R_ord[:, 1]):
        return f"{arm_name}: rep1 witness columns differ but G4[1,1] underflowed to 0.0", None
    p_ab_c = float(co_pre["raw_norms_sq"][0])
    p_ba_c = float(co_pre["raw_norms_sq"][1])

    probe_valid_flags: list[bool] = [True, True, True, True]
    if expect_gates:
        g_ab = rec.get("gate_ab")
        g_ba = rec.get("gate_ba")
        err_ab = _validate_gate_obs(f"{arm_name}.gate_ab", g_ab, canonical_current_power=p_ab_c)
        if err_ab is not None:
            return err_ab, None
        err_ba = _validate_gate_obs(f"{arm_name}.gate_ba", g_ba, canonical_current_power=p_ba_c)
        if err_ba is not None:
            return err_ba, None

        for gk, gval in (
            ("matrix_gate_ab", g_ab["matrix_gate_open"]),
            ("matrix_gate_ba", g_ba["matrix_gate_open"]),
            ("cue_response_gate_ab", g_ab["cue_response_gate_open"]),
            ("cue_response_gate_ba", g_ba["cue_response_gate_open"]),
            ("cue_power_gate_ab", g_ab["cue_power_gate_open"]),
            ("cue_power_gate_ba", g_ba["cue_power_gate_open"]),
        ):
            if not _is_strict_bool(rec.get(gk)) or rec[gk] != gval:
                return f"{arm_name}: {gk} disagrees with validated gate_obs", None
        if not is_f3:
            for nk, gval in (
                ("mass_ab", g_ab["transient_mass"]),
                ("mass_ba", g_ba["transient_mass"]),
                ("ratio_ab", g_ab["power_noise_ratio"]),
                ("cue_ratio_ab", g_ab["cue_power_noise_ratio"]),
                ("cue_exposure_ab", g_ab["cue_exposure_mass"]),
            ):
                if not _is_strict_real(rec.get(nk)) or not _nested_close(rec[nk], gval):
                    return f"{arm_name}: {nk} disagrees with validated gate_obs", None

        onset = rec.get("onset")
        if not isinstance(onset, dict):
            return f"{arm_name}: missing onset dict", None
        for ik in ("n_total", "n_valid", "n_multiview_cv", "total_step_caps"):
            if not _is_strict_int(onset.get(ik)):
                return f"{arm_name}: onset.{ik} must be strict int", None
        nt = onset["n_total"]
        nv = onset["n_valid"]
        ncv = onset["n_multiview_cv"]
        ncaps = onset["total_step_caps"]
        # Exact physical upper bound on total step caps: each valid multiview-CV probe requires >=3 uncapped sites on step 1 (R9-P1-3)!
        max_caps_bound = 4 * 2 * int(n_steps) * 24 - 3 * nv
        if nt != 4 or not (0 <= nv <= nt) or ncv != nv or not (0 <= ncaps <= max_caps_bound):
            return f"{arm_name}: invalid locked-CV onset counts (n_total={nt}, n_valid={nv}, n_multiview_cv={ncv}, caps={ncaps}, max_caps={max_caps_bound})", None

        pv = onset.get("probe_onset_valid")
        if not isinstance(pv, list) or len(pv) != 4 or not all(_is_strict_bool(x) for x in pv):
            return f"{arm_name}: onset.probe_onset_valid must be 4-element list of strict bools", None
        if sum(int(x) for x in pv) != nv:
            return f"{arm_name}: sum(onset.probe_onset_valid) != n_valid", None
        if pv[0] != g_ab["onset_valid"] or pv[1] != g_ba["onset_valid"]:
            return f"{arm_name}: onset.probe_onset_valid[:2] disagrees with gate_ab/gate_ba onset_valid", None
        probe_valid_flags = pv

        # Under locked Burg gating (S:1833), invalid onset on ANY of the 4 probes forces EXACT ZERO witness column (R8-P0-1 & R9-P1-1)!
        for p_idx in range(4):
            if (not probe_valid_flags[p_idx]) and float(np.max(np.abs(R_ord[:, p_idx]))) != 0.0:
                return f"{arm_name}: invalid onset on probe {p_idx} requires exact zero witness column", None

        rcos = onset.get("raw_cos_values")
        if not isinstance(rcos, list) or len(rcos) != nv:
            return f"{arm_name}: len(onset.raw_cos_values) must equal n_valid ({nv})", None
        if any((not _is_strict_real(c)) or float(c) < -1.0 - 1e-13 or float(c) > 1.0 + 1e-13 for c in rcos):
            return f"{arm_name}: onset.raw_cos_values contains invalid cosine", None
        med_c = onset.get("median_raw_cos")
        if nv == 0:
            if med_c is not None:
                return f"{arm_name}: onset.median_raw_cos must be None when n_valid == 0", None
        else:
            if not _is_strict_real(med_c) or abs(float(med_c) - float(np.median(rcos))) > 1e-14:
                return f"{arm_name}: onset.median_raw_cos disagrees with raw_cos_values", None

        fr = onset.get("max_fitted_plane_ratio_residual")
        ho = onset.get("max_heldout_third_site_err")
        if fr is not None and ((not _is_strict_real(fr)) or float(fr) < 0.0):
            return f"{arm_name}: invalid onset.max_fitted_plane_ratio_residual", None
        if ho is not None and ((not _is_strict_real(ho)) or float(ho) < 0.0):
            return f"{arm_name}: invalid onset.max_heldout_third_site_err", None
        if nv > 0:
            if fr is None or ho is None:
                return f"{arm_name}: onset fitted/heldout residuals missing when n_valid > 0", None
            if float(fr) > 5e-2:
                return f"{arm_name}: onset.max_fitted_plane_ratio_residual ({fr}) exceeds locked sensor limit 5e-2", None
            if float(ho) > 1e-3:
                return f"{arm_name}: onset.max_heldout_third_site_err ({ho}) exceeds locked CV threshold 1e-3", None

        ar = onset.get("abstain_reasons")
        if not isinstance(ar, dict) or any((not isinstance(k, str)) or (not _is_strict_int(v)) or v < 0 for k, v in ar.items()):
            return f"{arm_name}: invalid onset.abstain_reasons", None
        allowed_keys = {"OK_MULTIVIEW_CV"} | _KNOWN_ONSET_ABSTAIN_REASONS
        if any(k not in allowed_keys for k in ar.keys()):
            return f"{arm_name}: disallowed onset.abstain_reasons key(s) under locked CV: {sorted(set(ar.keys()) - allowed_keys)}", None
        if ar.get("OK_MULTIVIEW_CV", 0) != ncv:
            return f"{arm_name}: OK_MULTIVIEW_CV count ({ar.get('OK_MULTIVIEW_CV', 0)}) != n_multiview_cv ({ncv})", None
        if sum(v for k, v in ar.items() if k in _KNOWN_ONSET_ABSTAIN_REASONS) != (nt - nv):
            return f"{arm_name}: abstention reason counts disagree with n_total - n_valid", None

        if expect_lean_ref:
            lb = onset.get("max_lean_reference_bound")
            ae = onset.get("max_actual_coeff_err")
            ok_lb = onset.get("all_pairs_satisfy_lean_bound")
            if not _is_strict_bool(ok_lb):
                return f"{arm_name}: onset.all_pairs_satisfy_lean_bound must be strict bool", None
            if lb is not None and ((not _is_strict_real(lb)) or float(lb) < 0.0):
                return f"{arm_name}: invalid onset.max_lean_reference_bound", None
            if ae is not None and ((not _is_strict_real(ae)) or float(ae) < 0.0):
                return f"{arm_name}: invalid onset.max_actual_coeff_err", None
            if nv > 0 and (lb is None or ae is None):
                return f"{arm_name}: missing Lean reference bound fields when n_valid > 0", None
            if ok_lb and (lb is None or ae is None or float(ae) > float(lb) + 1e-12):
                return f"{arm_name}: all_pairs_satisfy_lean_bound contradicts max_actual_coeff_err > max_lean_reference_bound", None

    if expect_cold_unseen:
        ctrl_pairs = (
            (("cold", "cold_gate_obs"), ("unseen", "unseen_gate_obs"))
            if is_f3
            else (("cold", "cold_gate_obs"), ("unseen", "unseen_gate_obs"), ("ood", "ood_gate_obs"))
        )
        for prefix, gkey in ctrl_pairs:
            g_obs = rec.get(gkey)
            err_c = _validate_gate_obs(f"{arm_name}.{gkey}", g_obs)
            if err_c is not None:
                return err_c, None
            if not _is_strict_bool(rec.get(f"{prefix}_matrix_gate")) or rec[f"{prefix}_matrix_gate"] != g_obs["matrix_gate_open"]:
                return f"{arm_name}: {prefix}_matrix_gate disagrees with {gkey}", None
            if not _is_strict_bool(rec.get(f"{prefix}_cue_response_gate")) or rec[f"{prefix}_cue_response_gate"] != g_obs["cue_response_gate_open"]:
                return f"{arm_name}: {prefix}_cue_response_gate disagrees with {gkey}", None
            if not is_f3:
                if not _is_strict_real(rec.get(f"{prefix}_mass")) or not _nested_close(rec[f"{prefix}_mass"], g_obs["transient_mass"]):
                    return f"{arm_name}: {prefix}_mass disagrees with {gkey}", None
        if is_f3:
            upb = rec.get("unseen_phi_burg")
            if not _is_strict_real(upb) or float(upb) < 0.0 or float(upb) > 1.0 + 1e-12:
                return f"{arm_name}: unseen_phi_burg must be finite real in [0, 1]", None
            # Exact pure-multiplicative physical exposure bound & zero-Burg-weight readout check (R9-P1-3)!
            ug = rec["unseen_gate_obs"]
            upb_f = float(upb)
            max_unseen_exp = 96.0 * (upb_f * upb_f)
            if float(ug["cue_exposure_mass"]) > max_unseen_exp * (1.0 + 1e-12):
                return f"{arm_name}: unseen cue_exposure_mass ({ug['cue_exposure_mass']}) exceeds 96*unseen_phi_burg^2 ({max_unseen_exp})", None
            if upb_f == 0.0 and any(float(ug[zk]) != 0.0 for zk in ("current_power", "noise_power", "transient_mass", "cue_current_power", "cue_noise_power", "cue_transient_mass", "cue_exposure_mass")):
                return f"{arm_name}: unseen_phi_burg == 0 forces exact zero unseen readout under locked Burg gating", None
        else:
            if not _is_strict_real(rec.get("z_gap")) or float(rec["z_gap"]) < 0.0:
                return f"{arm_name}: z_gap must be finite non-negative real", None

    # Run EXACT SAME 60-digit Decimal canonical witness scorer & require 0.0 bit-exact parity on ALL 12 derived fields!
    co = _canonical_order_metrics_from_witness(R_ord, probe_valid_flags)
    for kf in (
        "diff_norm",
        "scale_ref",
        "rep_noise_norm",
        "s_ab2",
        "s_ba2",
        "replicable_order_margin",
        "scale_inv_order_margin",
        "blind_snr",
    ):
        if not _is_strict_real(co[kf]):
            return f"{arm_name}: canonical {kf} overflowed float64", None
        if not _strict_exact_equal(rec.get(kf), co[kf]):
            return f"{arm_name}: {kf}={rec.get(kf)!r} disagrees with canonical Euclidean witness ({co[kf]!r})", None

    if not _strict_exact_equal(rec.get("raw_norms_sq"), co["raw_norms_sq"]):
        return f"{arm_name}: raw_norms_sq disagrees with canonical Euclidean witness", None
    if not _strict_exact_equal(rec.get("order_diff_gram_4x4"), co["order_diff_gram_4x4"]):
        return f"{arm_name}: order_diff_gram_4x4 disagrees with canonical Euclidean witness", None
    if [d0, d1] != co["heldout_decision_vec"]:
        return f"{arm_name}: heldout_decision_vec={[d0, d1]} contradicts canonical derivation {co['heldout_decision_vec']}", None
    if rec["blind_sep"] != co["blind_sep"]:
        return f"{arm_name}: blind_sep={rec['blind_sep']} contradicts canonical {co['blind_sep']}", None

    canon = dict(rec)
    canon.update(co)
    return None, canon


def _validate_donor_arm_row(arm_name: str, rec: Any) -> tuple[Optional[str], Optional[dict[str, Any]]]:
    """
    Validate donor row directly from its exact 2-stage QR Euclidean coordinate witness
    (`donor_coord_witness_8x8`, `rel_noisy_unit_witness_4x5`, `fixed_noisy_unit_witness_4x5`)
    and require 0.0 bit-exact (`_strict_exact_equal`) parity on ALL 18 canonical derived fields
    (v13, closes R6–R12 Schur, Gram, cancellation, duplicate-cosine, and zero-readout classes by construction).
    """
    if not isinstance(rec, dict):
        return f"{arm_name}: donor arm record is not a dict", None
    pmask = rec.get("proto_valid_mask")
    emask = rec.get("eval_valid_mask")
    if not isinstance(pmask, list) or len(pmask) != 4 or not all(_is_strict_bool(x) for x in pmask):
        return f"{arm_name}: proto_valid_mask must be 4-element list of strict bools", None
    if not isinstance(emask, list) or len(emask) != 4 or not all(_is_strict_bool(x) for x in emask):
        return f"{arm_name}: eval_valid_mask must be 4-element list of strict bools", None

    for ik in ("n_valid_prototypes", "n_prototype_failures", "n_valid_evals", "n_abstentions"):
        if not _is_strict_int(rec.get(ik)) or not (0 <= rec[ik] <= 4):
            return f"{arm_name}: {ik} must be strict int in 0..4", None
    nvp = rec["n_valid_prototypes"]
    npf = rec["n_prototype_failures"]
    nve = rec["n_valid_evals"]
    nab = rec["n_abstentions"]
    if nvp != sum(int(x) for x in pmask) or nvp + npf != 4:
        return f"{arm_name}: prototype counts contradict proto_valid_mask", None
    if nve != sum(int(x) for x in emask) or nve + nab != 4:
        return f"{arm_name}: eval counts contradict eval_valid_mask", None
    if not _is_strict_bool(rec.get("complete_coverage")):
        return f"{arm_name}: complete_coverage must be strict bool", None
    exp_cov = bool(npf == 0 and nab == 0)
    if rec["complete_coverage"] != exp_cov:
        return f"{arm_name}: complete_coverage={rec['complete_coverage']} contradicts npf={npf}, nab={nab}", None

    # 1. Validate 8x8 Euclidean coordinate witness R_clean (`R_clean[4:, :4] == 0`, universal mask == norm > 1e-12)
    raw_R = rec.get("donor_coord_witness_8x8")
    if not isinstance(raw_R, list) or len(raw_R) != 8:
        return f"{arm_name}: donor_coord_witness_8x8 must be 8x8 list", None
    rows_R: list[list[float]] = []
    for row in raw_R:
        if not isinstance(row, list) or len(row) != 8 or any(not _is_strict_real(x) for x in row):
            return f"{arm_name}: invalid non-real entry in donor_coord_witness_8x8", None
        rows_R.append([float(x) for x in row])
    R_clean = np.array(rows_R, dtype=np.float64)
    if float(np.max(np.abs(R_clean[4:, :4]))) != 0.0:
        return f"{arm_name}: donor_coord_witness_8x8 prototype columns must have exact zero entries in rows 4..7", None
    for j in range(4):
        col_norm = _safe_norm(R_clean[:4, j])
        if not math.isfinite(col_norm):
            return f"{arm_name}: overflowed prototype witness column {j}", None
        if not pmask[j]:
            if float(np.max(np.abs(R_clean[:, j]))) != 0.0:
                return f"{arm_name}: invalid prototype {j} must have exact zero witness column", None
        elif col_norm <= 1e-12:
            return f"{arm_name}: valid prototype {j} contradicts witness norm {col_norm}", None
    for i in range(4):
        col_norm = _safe_norm(R_clean[:, 4 + i])
        if not math.isfinite(col_norm):
            return f"{arm_name}: overflowed eval witness column {i}", None
        if not emask[i]:
            if float(np.max(np.abs(R_clean[:, 4 + i]))) != 0.0:
                return f"{arm_name}: invalid eval {i} must have exact zero witness column", None
        elif col_norm <= 1e-12:
            return f"{arm_name}: valid eval {i} contradicts witness norm {col_norm}", None
    with np.errstate(over="ignore", invalid="ignore"):
        g8_chk = R_clean.T @ R_clean
    if not bool(np.all(np.isfinite(g8_chk))):
        return f"{arm_name}: donor_coord_witness_8x8 Gram product overflowed float64", None

    # 2. Validate 4x5 unit Euclidean noisy evaluation witnesses (non-None iff emask[i], w[4] >= 0, ||w||_2 == 1)
    def _validate_noisy_unit_witness(wkey: str) -> tuple[Optional[str], Optional[list[Optional[list[float]]]]]:
        raw_W = rec.get(wkey)
        if not isinstance(raw_W, list) or len(raw_W) != 4:
            return f"{arm_name}: {wkey} must be 4-element list", None
        parsed_W: list[Optional[list[float]]] = [None, None, None, None]
        for i in range(4):
            wi = raw_W[i]
            if not emask[i]:
                if wi is not None:
                    return f"{arm_name}: {wkey}[{i}] must be None when eval {i} is invalid", None
                continue
            if not isinstance(wi, list) or len(wi) != 5 or any(not _is_strict_real(x) for x in wi):
                return f"{arm_name}: {wkey}[{i}] must be 5-element finite real unit vector when eval {i} is valid", None
            wf = [float(x) for x in wi]
            if wf[4] < 0.0:
                return f"{arm_name}: {wkey}[{i}][4] orthogonal residual norm must be non-negative", None
            wn = float(np.linalg.norm(np.asarray(wf, dtype=np.float64)))
            if (not math.isfinite(wn)) or abs(wn - 1.0) > 1e-12:
                return f"{arm_name}: {wkey}[{i}] is not a unit vector (||w||={wn})", None
            parsed_W[i] = wf
        return None, parsed_W

    err_wr, W_rel = _validate_noisy_unit_witness("rel_noisy_unit_witness_4x5")
    if err_wr is not None or W_rel is None:
        return err_wr, None
    err_wf, W_fix = _validate_noisy_unit_witness("fixed_noisy_unit_witness_4x5")
    if err_wf is not None or W_fix is None:
        return err_wf, None

    # 3. Run EXACT SAME canonical witness scorer as producer & require 0.0 bit-exact parity on ALL 18 derived fields!
    cd = _canonical_donor_metrics_from_witness(R_clean, W_rel, W_fix, pmask, emask)
    if any(not _is_strict_real(cd[ck]) for ck in ("wc_c", "bc_c", "cm_c", "cw_c", "cb_c", "cnet_c", "rms_c", "fisher_c")):
        return f"{arm_name}: canonical Euclidean witness metric overflowed float64", None
    for ak, ckey in (("clean_acc", "clean_acc_c"), ("rel_noisy_acc", "rel_acc_c"), ("fixed_noisy_acc", "fix_acc_c")):
        fv = cd[ckey]
        if fv not in _EXACT_QUARTER_ACCS:
            return f"{arm_name}: canonical {ak}={fv!r} not in exact quarters", None
        if not _strict_exact_equal(rec.get(ak), fv):
            return f"{arm_name}: {ak}={rec.get(ak)!r} disagrees with canonical Euclidean witness ({fv!r})", None

    for rk, ckey in (
        ("within_cos", "wc_c"),
        ("between_cos", "bc_c"),
        ("cosine_margin", "cm_c"),
        ("centered_within_sep_norm", "cw_c"),
        ("centered_between_sep_norm", "cb_c"),
        ("centered_net_donor_separation", "cnet_c"),
        ("rms_rep_norm", "rms_c"),
        ("fisher_snr", "fisher_c"),
        ("proto_norms", "pnorms_c"),
        ("eval_norms", "enorms_c"),
        ("proto_gram_cos", "gmat_c"),
        ("clean_cos_matrix", "cmat_c"),
        ("rel_noisy_cos_matrix", "rel_cmat_c"),
        ("fixed_noisy_cos_matrix", "fix_cmat_c"),
        ("donor_gram_8x8", "G8_c"),
    ):
        if not _strict_exact_equal(rec.get(rk), cd[ckey]):
            return f"{arm_name}: {rk} disagrees with canonical Euclidean witness reconstruction", None

    canon = dict(rec)
    canon.update({
        "clean_acc": cd["clean_acc_c"],
        "rel_noisy_acc": cd["rel_acc_c"],
        "fixed_noisy_acc": cd["fix_acc_c"],
        "within_cos": cd["wc_c"],
        "between_cos": cd["bc_c"],
        "cosine_margin": cd["cm_c"],
        "centered_within_sep_norm": cd["cw_c"],
        "centered_between_sep_norm": cd["cb_c"],
        "centered_net_donor_separation": cd["cnet_c"],
        "rms_rep_norm": cd["rms_c"],
        "fisher_snr": cd["fisher_c"],
        "proto_norms": cd["pnorms_c"],
        "eval_norms": cd["enorms_c"],
        "proto_gram_cos": cd["gmat_c"],
        "clean_cos_matrix": cd["cmat_c"],
        "rel_noisy_cos_matrix": cd["rel_cmat_c"],
        "fixed_noisy_cos_matrix": cd["fix_cmat_c"],
        "donor_gram_8x8": cd["G8_c"],
    })
    return None, canon


def _expected_conf_prose_tokens(
    word_vecs: dict[str, np.ndarray],
) -> tuple[list[dict[str, dict[str, int]]], list[dict[str, Any]]]:
    """Deterministically compute exact confirmatory per_stream_tokens counts against the live manifold vocab (R9-P1-4)."""
    def _cnt(text: str) -> dict[str, int]:
        toks = _tokenize_content(text)
        ret = sum(1 for w in toks if w in word_vecs)
        return {"retained": ret, "oov_skipped": len(toks) - ret}

    passages = CONF_HELD_OUT_PROSE_PASSAGES
    domain_names = ("astronomy", "botany", "acoustics", "maritime")
    ord_toks: list[dict[str, dict[str, int]]] = []
    for da, db, i1, i2, b1, b2, _ in CONF_PROSE_ORDER_SCENARIOS:
        ord_toks.append({
            "rep1_dom_a": _cnt(passages[da][i1]),
            "rep1_dom_b": _cnt(passages[db][i1]),
            "rep2_dom_a": _cnt(passages[da][i2]),
            "rep2_dom_b": _cnt(passages[db][i2]),
            "bridge1": _cnt(passages["bridge"][b1]),
            "bridge2": _cnt(passages["bridge"][b2]),
        })
    don_toks: list[dict[str, Any]] = []
    for r1t, r2t, b1, b2, _ in CONF_PROSE_DONOR_SCENARIOS:
        don_toks.append({
            "rep1": {domain_names[di]: _cnt(passages[domain_names[di]][r1t[di]]) for di in range(4)},
            "rep2": {domain_names[di]: _cnt(passages[domain_names[di]][r2t[di]]) for di in range(4)},
            "bridge1": _cnt(passages["bridge"][b1]),
            "bridge2": _cnt(passages["bridge"][b2]),
        })
    return ord_toks, don_toks


def evaluate_preregistered_verdicts(
    f1: dict[str, Any], f2: dict[str, Any], f3: dict[str, Any], *, is_confirmatory: bool
) -> dict[str, Any]:
    if not is_confirmatory:
        return {"mode": "dry_run", "note": "Pre-registered confirmatory verdicts evaluated in --confirmatory mode only."}

    def _fail_all(reason: str) -> dict[str, Any]:
        verdicts = {
            "H1a_living_order_and_both_gates": False,
            "H1b_isolated_KA_transplant": False,
            "H1c_unconfounded_readout_nonsmearing_order": False,
            "H1d_purity_frame_cv_zero_false": False,
            "H2a_matched_unigram_relational_donors": False,
            "H2b_isolated_transplants_and_symCLR_donors": False,
            "H2c_unconfounded_readout_nonsmearing_donor": False,
            "H3_heldout_natural_prose_stream": False,
        }
        return {
            "mode": "confirmatory",
            "universal_integrity_ok": False,
            "integrity_failure_reason": reason,
            "all_passed": False,
            "passed_count": 0,
            "total_hypotheses": len(verdicts),
            "verdicts": verdicts,
        }

    try:
        if not (isinstance(f1, dict) and isinstance(f2, dict) and isinstance(f3, dict)):
            return _fail_all("Top-level family payloads must be dicts")

        r1_01 = f1["per_world_dt01"]
        r1_005 = f1["per_world_dt005"]
        r2 = f2["per_world"]
        r3o = f3["per_scenario_order"]
        r3d = f3["per_scenario_donor"]
        if not all(isinstance(x, list) for x in (r1_01, r1_005, r2, r3o, r3d)):
            return _fail_all("Row collections must be lists")

        # 1. Strict Seed, Split, Scenario Identity & Arm-Set Preconditions (zero bool/float truncation!)
        def _strict_seeds_match(rows_seq: list[Any], expected: Sequence[int]) -> bool:
            if len(rows_seq) != len(expected):
                return False
            for r, exp_s in zip(rows_seq, expected):
                if not isinstance(r, dict) or not _is_strict_int(r.get("seed")) or r["seed"] != exp_s:
                    return False
            return True

        if (
            not _is_strict_int(f1.get("n_worlds"))
            or f1["n_worlds"] != 24
            or not _strict_seeds_match(r1_01, CONF_F1_SEEDS)
            or not _strict_seeds_match(r1_005, CONF_F1_SEEDS)
        ):
            return _fail_all("F1 seed schedule or world cardinality mismatch")

        if (
            not _is_strict_int(f2.get("n_worlds"))
            or f2["n_worlds"] != 24
            or not _strict_seeds_match(r2, CONF_F2_SEEDS)
        ):
            return _fail_all("F2 seed schedule or world cardinality mismatch")

        if (
            f3.get("split") != "confirmatory"
            or not _is_strict_int(f3.get("n_scenarios"))
            or f3["n_scenarios"] != 16
            or not _strict_seeds_match(r3o, CONF_F3_SEEDS)
            or not _strict_seeds_match(r3d, CONF_F3_SEEDS)
        ):
            return _fail_all("F3 split, seed schedule, or scenario cardinality mismatch")

        if not all(r.get("split") == "confirmatory" for r in r3o) or not all(r.get("split") == "confirmatory" for r in r3d):
            return _fail_all("F3 row-level split tag is not 'confirmatory'")

        # Verify COMPLETE confirmatory order & donor scenario tuples (R4-P1-1)!
        for idx, r in enumerate(r3o):
            da, db, exp_i1, exp_i2, exp_b1, exp_b2, exp_pw = CONF_PROSE_ORDER_SCENARIOS[idx]
            exp_unseen = UNSEEN_LAW_WORDS[idx % len(UNSEEN_LAW_WORDS)]
            si = r.get("sentence_indices")
            if (
                r.get("pair") != f"{da}_vs_{db}"
                or not isinstance(si, dict)
                or set(si.keys()) != {"rep1", "rep2", "bridge1", "bridge2"}
                or not all(_is_strict_int(si[k]) for k in ("rep1", "rep2", "bridge1", "bridge2"))
                or (si["rep1"], si["rep2"], si["bridge1"], si["bridge2"]) != (exp_i1, exp_i2, exp_b1, exp_b2)
                or r.get("probe_word") != exp_pw
                or r.get("unseen_oov_word") != exp_unseen
            ):
                return _fail_all(f"F3 order row {idx} does not match complete CONF_PROSE_ORDER_SCENARIOS tuple")

        unord_don = set()
        for idx, r in enumerate(r3d):
            ni = r.get("narrative_indices")
            exp_r1, exp_r2, exp_b1, exp_b2, exp_pw = CONF_PROSE_DONOR_SCENARIOS[idx]
            if (
                not isinstance(ni, dict)
                or not isinstance(ni.get("rep1"), list)
                or not isinstance(ni.get("rep2"), list)
                or not all(_is_strict_int(x) for x in ni["rep1"])
                or not all(_is_strict_int(x) for x in ni["rep2"])
                or not _is_strict_int(ni.get("bridge1"))
                or not _is_strict_int(ni.get("bridge2"))
                or tuple(ni["rep1"]) != exp_r1
                or tuple(ni["rep2"]) != exp_r2
                or ni["bridge1"] != exp_b1
                or ni["bridge2"] != exp_b2
                or r.get("probe_word") != exp_pw
            ):
                return _fail_all(f"F3 donor row {idx} does not match complete CONF_PROSE_DONOR_SCENARIOS tuple")
            unord_don.add(frozenset((exp_r1, exp_r2)))
        if len(unord_don) != 16:
            return _fail_all("F3 donor rows lack 16 unique unordered narrative pairs")

        # Exact live-corpus & live-manifold strict-type binding of prose_manifold_meta & per_stream_tokens (R9-P1-4 & R10-P1-4)!
        live_wvecs, _, exp_pm_meta = build_train_only_prose_manifold(dim=12)
        if not _strict_exact_equal(f3.get("prose_manifold_meta"), exp_pm_meta):
            return _fail_all("F3 prose_manifold_meta does not match live deterministic corpus & manifold metadata")
        exp_ord_toks, exp_don_toks = _expected_conf_prose_tokens(live_wvecs)
        for idx, r in enumerate(r3o):
            if not _strict_exact_equal(r.get("per_stream_tokens"), exp_ord_toks[idx]):
                return _fail_all(f"F3 order row {idx} per_stream_tokens disagrees with live confirmatory corpus tokenization")
        for idx, r in enumerate(r3d):
            if not _strict_exact_equal(r.get("per_stream_tokens"), exp_don_toks[idx]):
                return _fail_all(f"F3 donor row {idx} per_stream_tokens disagrees with live confirmatory corpus tokenization")

        # 2. Strict Per-Row Gram-Closed Validation, Canonical Reconstruction & Cross-Arm Physical Checks!
        exp_f1_set = set(EXPECTED_F1_ARMS)
        exp_f2_set = set(EXPECTED_F2_ARMS)
        exp_f3o_set = set(EXPECTED_F3_ORDER_ARMS)
        exp_f3d_set = set(EXPECTED_F3_DONOR_ARMS)

        def _check_shared_onset(tag_o: str, lf_arm: dict[str, Any], fl_arm: dict[str, Any]) -> Optional[str]:
            # Exact strict-type bit-for-bit equality on shared onset & cue_exposure_mass (blocks R8-P0-2 & R10-P1-4!)
            o_lf = lf_arm["onset"]
            o_fl = fl_arm["onset"]
            for ok in _SHARED_ONSET_KEYS:
                if not _strict_exact_equal(o_fl.get(ok), o_lf.get(ok)):
                    return f"{tag_o}: living_flat_matched_ro onset.{ok} does not match paired living_frontier_ro identically"
            for gk in ("gate_ab", "gate_ba"):
                if not _strict_exact_equal(fl_arm[gk]["cue_exposure_mass"], lf_arm[gk]["cue_exposure_mass"]):
                    return f"{tag_o}: living_flat_matched_ro {gk}.cue_exposure_mass does not match paired living_frontier_ro identically"
            return None

        def _check_f1_cue_vec_link(tag_c: str, lf_arm: dict[str, Any], cv_arm: dict[str, Any]) -> Optional[str]:
            R_lf = np.asarray(lf_arm["order_coord_witness_4x4"], dtype=np.float64)
            R_cv = np.asarray(cv_arm["order_coord_witness_4x4"], dtype=np.float64)
            # 1. Exact per-probe skew contraction for ALL 4 probes including T==0 => Tq==0 (closes R13-P1-4)!
            norms_lf = [_safe_norm(R_lf[:, p_idx]) for p_idx in range(4)]
            active: list[int] = []
            for p_idx in range(4):
                n_lf = norms_lf[p_idx]
                n_cv = _safe_norm(R_cv[:, p_idx])
                if n_lf == 0.0:
                    if n_cv != 0.0 or float(cv_arm["raw_norms_sq"][p_idx]) != 0.0:
                        return f"{tag_c}: living_cue_vec probe {p_idx} nonzero against exact zero living_frontier_ro"
                else:
                    if n_cv > (n_lf / math.sqrt(2.0)) * (1.0 + 1e-12):
                        return f"{tag_c}: living_cue_vec probe {p_idx} norm ({n_cv}) exceeds ||T||/sqrt(2) ({n_lf/math.sqrt(2.0)})"
                    active.append(p_idx)
            # 2. Exact duplicate-column preservation & column-normalized Douglas-Lemma SVD joint contraction (closes R14-P0-2 & R14-P1-2 jointly)!
            if active:
                for ai in range(len(active)):
                    for bi in range(ai + 1, len(active)):
                        ia, ib = active[ai], active[bi]
                        if np.array_equal(R_lf[:, ia], R_lf[:, ib]) and not np.array_equal(R_cv[:, ia], R_cv[:, ib]):
                            return f"{tag_c}: living_cue_vec disagrees on identical living_frontier_ro columns ({ia},{ib})"
                Rlf_n = np.column_stack([R_lf[:, j] / norms_lf[j] for j in active])
                Rcv_n = np.column_stack([R_cv[:, j] / norms_lf[j] for j in active])
                _, s_vals, Vt = np.linalg.svd(Rlf_n, full_matrices=True)
                k_act = len(active)
                s_full = np.zeros(k_act, dtype=np.float64)
                s_full[: len(s_vals)] = s_vals
                Z_proj = Rcv_n @ Vt.T
                eps_qr = 3e-15
                # AM-GM holds simultaneously for ALL theta > 0: check BOTH tight multiplicative (1e-10) AND tight nullspace (3e-12)!
                for theta in (1e-10, 1e-6):
                    tau_sq = (1.0 + 1.0 / theta) * (eps_qr * eps_qr)
                    denom = np.sqrt(0.5 * (1.0 + theta) * (s_full * s_full) + tau_sq)
                    smax = float(np.linalg.svd(Z_proj / denom[None, :], compute_uv=False)[0])
                    if (not math.isfinite(smax)) or smax > 1.0:
                        return f"{tag_c}: living_cue_vec violates rank-aware joint skew contraction (theta={theta:.0e}, smax={smax:.6e} > 1)"
            pab_cv = float(cv_arm["raw_norms_sq"][0])
            pba_cv = float(cv_arm["raw_norms_sq"][1])
            pab_lf = float(lf_arm["raw_norms_sq"][0])
            pba_lf = float(lf_arm["raw_norms_sq"][1])
            # 3. Bidirectional canonical cue-gate boundary check against living_cue_vec (R7-P0-1)!
            err_ab = _validate_gate_obs(
                f"{tag_c}.living_frontier_ro.gate_ab",
                lf_arm["gate_ab"],
                canonical_current_power=pab_lf,
                canonical_cue_current_power=pab_cv,
            )
            if err_ab is not None:
                return err_ab
            err_ba = _validate_gate_obs(
                f"{tag_c}.living_frontier_ro.gate_ba",
                lf_arm["gate_ba"],
                canonical_current_power=pba_lf,
                canonical_cue_current_power=pba_cv,
            )
            if err_ba is not None:
                return err_ba
            return None

        def _check_order_static_gram_zzt(tag_g: str, sgz_arm: dict[str, Any]) -> Optional[str]:
            # Scale-aware PSD inner-product check directly on order witness R^T R (R9-P1-5)!
            R_g = np.asarray(sgz_arm["order_coord_witness_4x4"], dtype=np.float64)
            M = R_g.T @ R_g
            m_scale = max(1.0, float(np.max(np.abs(M))))
            if float(np.min(M)) < -1e-12 * m_scale:
                return f"{tag_g}: static_gram_ZZt has impossible negative PSD inner product ({float(np.min(M)):.3e})"
            for idx_r, lbl in enumerate(("r1a", "r1b", "r2a", "r2b")):
                val = float(sgz_arm["raw_norms_sq"][idx_r])
                if val < 48.0 - 1e-8 or val > 576.0 + 1e-8:
                    return f"{tag_g}: static_gram_ZZt ||{lbl}||_F^2 ({val}) outside physical bounds [48, 576]"
            return None

        def _check_donor_static_gram_zzt(tag_g: str, sgz_arm: dict[str, Any]) -> Optional[str]:
            G8 = np.asarray(sgz_arm["donor_gram_8x8"], dtype=np.float64)
            m_scale = max(1.0, float(np.max(np.abs(G8))))
            if float(np.min(G8)) < -1e-12 * m_scale:
                return f"{tag_g}: static_gram_ZZt has impossible negative PSD inner product ({float(np.min(G8)):.3e})"
            for idx_z in range(8):
                val = float(G8[idx_z, idx_z])
                if val < 48.0 - 1e-8 or val > 576.0 + 1e-8:
                    return f"{tag_g}: static_gram_ZZt diagonal [{idx_z}] ({val}) outside physical bounds [48, 576]"
            return None

        def _check_static_z_vs_gram_consistency(
            tag_zg: str, sfz_arm: dict[str, Any], sgz_arm: dict[str, Any], *, is_order: bool
        ) -> Optional[str]:
            # Exact Cauchy-Schwarz & Lipschitz cross-validation between static_full_Z and static_gram_ZZt (R9-P0-2)!
            if is_order:
                R_z = np.asarray(sfz_arm["order_coord_witness_4x4"], dtype=np.float64)
                R_g = np.asarray(sgz_arm["order_coord_witness_4x4"], dtype=np.float64)
                G_z = R_z.T @ R_z
                G_g = R_g.T @ R_g
                n_e = 4
            else:
                G_z = np.asarray(sfz_arm["donor_gram_8x8"], dtype=np.float64)
                G_g = np.asarray(sgz_arm["donor_gram_8x8"], dtype=np.float64)
                n_e = 8
            for a in range(n_e):
                for b in range(a, n_e):
                    ip_z = float(G_z[a, b])
                    ip_g = float(G_g[a, b])
                    if ip_g < (ip_z * ip_z) / 12.0 - 1e-8:
                        return f"{tag_zg}: <ZZ^T, WW^T>_F ({ip_g}) < <Z, W>_F^2/12 ({(ip_z*ip_z)/12.0}) at ({a},{b})"
                    diff_g_sq = float(G_g[a, a] + G_g[b, b] - 2.0 * ip_g)
                    lip_ub = 96.0 * max(0.0, 48.0 - 2.0 * abs(ip_z))
                    if diff_g_sq > lip_ub + 1e-7:
                        return f"{tag_zg}: ||ZZ^T - WW^T||_F^2 ({diff_g_sq}) violates sign-invariant Lipschitz bound ({lip_ub}) at ({a},{b})"
            return None

        def _check_order_matched_null_identity(tag_m: str, mn_arm: dict[str, Any]) -> Optional[str]:
            # Exact bit-for-bit AB==BA witness identity across rep1 & rep2 (R9-P1-2 & v14)!
            R = np.asarray(mn_arm["order_coord_witness_4x4"], dtype=np.float64)
            if not (np.array_equal(R[:, 0], R[:, 1]) and np.array_equal(R[:, 2], R[:, 3])):
                return f"{tag_m}: trans_matched_null order witness violates exact AB==BA identity across rep1/rep2"
            if not _strict_exact_equal(mn_arm["gate_ab"], mn_arm["gate_ba"]):
                return f"{tag_m}: trans_matched_null gate_ab != gate_ba"
            return None

        def _check_donor_matched_null_identity(tag_m: str, mn_arm: dict[str, Any]) -> Optional[str]:
            # Exact bit-for-bit identical prototype columns AND identical eval columns on R_clean (R10-P1-3 & v13!)
            R = np.asarray(mn_arm["donor_coord_witness_8x8"], dtype=np.float64)
            if not all(np.array_equal(R[:, j], R[:, 0]) for j in range(1, 4)):
                return f"{tag_m}: trans_matched_null prototype witness columns are not bit-exact identical"
            if not all(np.array_equal(R[:, 4 + i], R[:, 4]) for i in range(1, 4)):
                return f"{tag_m}: trans_matched_null eval witness columns are not bit-exact identical"
            return None

        def _check_shared_perm_train_history(tag_p: str, pc_arm: dict[str, Any], ps_arm: dict[str, Any]) -> Optional[str]:
            # Exact bit-for-bit shared rep1 training-history witness identity (R12-P0-1 & v14)!
            R_pc = np.asarray(pc_arm["order_coord_witness_4x4"], dtype=np.float64)
            R_ps = np.asarray(ps_arm["order_coord_witness_4x4"], dtype=np.float64)
            if not np.array_equal(R_pc[:, :2], R_ps[:, :2]):
                return f"{tag_p}: permuted_shared_order rep1 witness columns disagree with permuted_chance_null"
            if not _strict_exact_equal(ps_arm["raw_norms_sq"][:2], pc_arm["raw_norms_sq"][:2]):
                return f"{tag_p}: permuted_shared_order rep1 raw_norms_sq disagrees with permuted_chance_null"
            for gk in ("gate_ab", "gate_ba"):
                if not _strict_exact_equal(ps_arm[gk], pc_arm[gk]):
                    return f"{tag_p}: permuted_shared_order {gk} disagrees with permuted_chance_null"
            if not _strict_exact_equal(ps_arm["onset"]["probe_onset_valid"][:2], pc_arm["onset"]["probe_onset_valid"][:2]):
                return f"{tag_p}: permuted_shared_order rep1 onset validity disagrees with permuted_chance_null"
            n_v1 = sum(int(x) for x in pc_arm["onset"]["probe_onset_valid"][:2])
            if not _strict_exact_equal(ps_arm["onset"]["raw_cos_values"][:n_v1], pc_arm["onset"]["raw_cos_values"][:n_v1]):
                return f"{tag_p}: permuted_shared_order rep1 onset cosines disagree with permuted_chance_null"
            return None

        def _check_order_static_pull_q(tag_p: str, spq_arm: dict[str, Any]) -> Optional[str]:
            # Scale-safe exact coordinate zero OR unit norm directly on order_coord_witness_4x4 (closes R9-P0-3 & R14-P0-3)!
            R_pq = np.asarray(spq_arm["order_coord_witness_4x4"], dtype=np.float64)
            for idx_r, lbl in enumerate(("r1a", "r1b", "r2a", "r2b")):
                col = R_pq[:, idx_r]
                cn = _safe_norm(col)
                val_sq = float(spq_arm["raw_norms_sq"][idx_r])
                if float(np.max(np.abs(col))) == 0.0:
                    if val_sq != 0.0:
                        return f"{tag_p}: static_pull_q exact zero column {lbl} has nonzero raw_norms_sq ({val_sq})"
                elif not (abs(cn - 1.0) <= 1e-12 and abs(val_sq - 1.0) <= 1e-12):
                    return f"{tag_p}: static_pull_q ||{lbl}|| ({cn}) must be exact zero vector or unit norm 1.0"
            return None

        def _check_donor_static_pull_q(tag_p: str, spq_arm: dict[str, Any]) -> Optional[str]:
            R_pq = np.asarray(spq_arm["donor_coord_witness_8x8"], dtype=np.float64)
            G8 = np.asarray(spq_arm["donor_gram_8x8"], dtype=np.float64)
            for idx_q in range(8):
                col = R_pq[:4, idx_q] if idx_q < 4 else R_pq[:, idx_q]
                cn = _safe_norm(col)
                val_sq = float(G8[idx_q, idx_q])
                if float(np.max(np.abs(col))) == 0.0:
                    if val_sq != 0.0:
                        return f"{tag_p}: static_pull_q exact zero donor column [{idx_q}] has nonzero diag ({val_sq})"
                elif not (abs(cn - 1.0) <= 1e-12 and abs(val_sq - 1.0) <= 1e-12):
                    return f"{tag_p}: static_pull_q donor norm [{idx_q}] ({cn}) must be exact zero vector or unit norm 1.0"
            return None

        def _check_order_static_full_z(tag_s: str, sfz_arm: dict[str, Any]) -> Optional[str]:
            R_z = np.asarray(sfz_arm["order_coord_witness_4x4"], dtype=np.float64)
            sqrt24 = math.sqrt(24.0)
            for idx_r, lbl in enumerate(("r1a", "r1b", "r2a", "r2b")):
                cn = _safe_norm(R_z[:, idx_r])
                val = float(sfz_arm["raw_norms_sq"][idx_r])
                if abs(cn - sqrt24) > 1e-8 or abs(val - 24.0) > 1e-8:
                    return f"{tag_s}: static_full_Z ||{lbl}||^2 ({val}) != 24.0"
            return None

        def _check_donor_static_full_z(tag_s: str, sfz_arm: dict[str, Any]) -> Optional[str]:
            R_z = np.asarray(sfz_arm["donor_coord_witness_8x8"], dtype=np.float64)
            G8 = np.asarray(sfz_arm["donor_gram_8x8"], dtype=np.float64)
            sqrt24 = math.sqrt(24.0)
            for idx_z in range(8):
                col = R_z[:4, idx_z] if idx_z < 4 else R_z[:, idx_z]
                cn = _safe_norm(col)
                if abs(cn - sqrt24) > 1e-8 or abs(float(G8[idx_z, idx_z]) - 24.0) > 1e-8:
                    return f"{tag_s}: static_full_Z diagonal [{idx_z}] ({float(G8[idx_z, idx_z])}) != 24.0"
            return None

        def _check_donor_reassigned_derangement(tag_r: str, lf_d: dict[str, Any], rea_d: dict[str, Any]) -> Optional[str]:
            # Exact bit-for-bit prototype-subspace derangement + per-entry scale-invariant orth-complement Gram (blocks R8-P0-5!)
            if rea_d["proto_valid_mask"] != lf_d["proto_valid_mask"]:
                return f"{tag_r}: donor_reassigned_null proto_valid_mask disagrees with living_frontier_ro"
            R_lf = np.asarray(lf_d["donor_coord_witness_8x8"], dtype=np.float64)
            R_rea = np.asarray(rea_d["donor_coord_witness_8x8"], dtype=np.float64)
            if not np.array_equal(R_rea[:4, :4], R_lf[:4, :4]):
                return f"{tag_r}: donor_reassigned_null prototype witness does not match living_frontier_ro identically"
            for pi in _DERANGEMENTS_4:
                if rea_d["eval_valid_mask"] != [lf_d["eval_valid_mask"][pi[i]] for i in range(4)]:
                    continue
                if not all(np.array_equal(R_rea[:4, 4 + i], R_lf[:4, 4 + pi[i]]) for i in range(4)):
                    continue
                orth_ok = True
                for i in range(4):
                    v_ri = R_rea[4:, 4 + i]
                    v_li = R_lf[4:, 4 + pi[i]]
                    n_ri = _safe_norm(v_ri)
                    n_li = _safe_norm(v_li)
                    if n_li == 0.0:
                        if n_ri != 0.0:
                            orth_ok = False
                            break
                        continue
                    if abs(n_ri - n_li) > 1e-13 * n_li:
                        orth_ok = False
                        break
                    for l in range(i, 4):
                        v_rl = R_rea[4:, 4 + l]
                        v_ll = R_lf[4:, 4 + pi[l]]
                        n_ll = _safe_norm(v_ll)
                        if n_ll == 0.0:
                            if _safe_norm(v_rl) != 0.0:
                                orth_ok = False
                                break
                            continue
                        # Scale before dot so n_li * n_ll can never overflow float64 (R13-P1-5)!
                        if abs(float(np.dot(v_ri / n_li, v_rl / n_ll)) - float(np.dot(v_li / n_li, v_ll / n_ll))) > 1e-13:
                            orth_ok = False
                            break
                    if not orth_ok:
                        break
                if orth_ok:
                    return None
            return f"{tag_r}: donor_reassigned_null is NOT an exact derangement of living_frontier_ro evaluations"

        canon_r1_01: list[dict[str, Any]] = []
        canon_r1_005: list[dict[str, Any]] = []
        for tag, rows_f1, canon_dst, n_st in (("dt01", r1_01, canon_r1_01, 80), ("dt005", r1_005, canon_r1_005, 160)):
            for w_idx, r in enumerate(rows_f1):
                if not isinstance(r.get("arms"), dict) or set(r["arms"].keys()) != exp_f1_set:
                    return _fail_all(f"F1 {tag} row {w_idx} arm set mismatch")
                for ak in ("birth_endogenous_tangent", "max_transplant_z_gap", "max_p_hist_ab_ba_comm_gap"):
                    if not _is_strict_real(r.get(ak)) or float(r[ak]) < 0.0:
                        return _fail_all(f"F1 {tag} row {w_idx}: invalid non-negative audit field {ak}")
                cc = r.get("conditional_cov")
                if (
                    not isinstance(cc, dict)
                    or not _is_strict_real(cc.get("reflection_max_err"))
                    or float(cc["reflection_max_err"]) < 0.0
                    or not _is_strict_real(cc.get("proper_rot_max_err"))
                    or float(cc["proper_rot_max_err"]) < 0.0
                    or not _is_strict_int(cc.get("trajectories_checked_per_transform"))
                    or cc["trajectories_checked_per_transform"] != 4
                ):
                    return _fail_all(f"F1 {tag} row {w_idx}: invalid per-row conditional_cov")
                if tag == "dt01":
                    tc = r.get("train_contrast_cos_dt01_vs_dt005")
                    ti = r.get("train_contrast_inner_dt01_vs_dt005")
                    if not _is_strict_real(tc) or float(tc) < -1.0 - 1e-12 or float(tc) > 1.0 + 1e-12:
                        return _fail_all(f"F1 dt01 row {w_idx}: invalid train_contrast_cos_dt01_vs_dt005")
                    if not _is_strict_real(ti):
                        return _fail_all(f"F1 dt01 row {w_idx}: invalid train_contrast_inner_dt01_vs_dt005")
                c_arms: dict[str, Any] = {}
                for arm_name, arec in r["arms"].items():
                    err, crec = _validate_order_arm_row(
                        f"F1.{tag}[{w_idx}].{arm_name}",
                        arec,
                        expect_gates=(arm_name not in _F1_NON_GATE_ARMS),
                        expect_cold_unseen=(arm_name == "living_frontier_ro"),
                        expect_lean_ref=(arm_name == "living_frontier_ro"),
                        is_f3=False,
                        n_steps=n_st,
                    )
                    if err is not None or crec is None:
                        return _fail_all(err or "F1 order validation failed")
                    c_arms[arm_name] = crec
                err_sz = _check_order_static_full_z(f"F1.{tag}[{w_idx}]", c_arms["static_full_Z"])
                if err_sz is not None:
                    return _fail_all(err_sz)
                err_sg = _check_order_static_gram_zzt(f"F1.{tag}[{w_idx}]", c_arms["static_gram_ZZt"])
                if err_sg is not None:
                    return _fail_all(err_sg)
                err_zg = _check_static_z_vs_gram_consistency(f"F1.{tag}[{w_idx}]", c_arms["static_full_Z"], c_arms["static_gram_ZZt"], is_order=True)
                if err_zg is not None:
                    return _fail_all(err_zg)
                err_pq = _check_order_static_pull_q(f"F1.{tag}[{w_idx}]", c_arms["static_pull_q"])
                if err_pq is not None:
                    return _fail_all(err_pq)
                err_cv = _check_f1_cue_vec_link(f"F1.{tag}[{w_idx}]", c_arms["living_frontier_ro"], c_arms["living_cue_vec"])
                if err_cv is not None:
                    return _fail_all(err_cv)
                err_pm = _check_shared_perm_train_history(f"F1.{tag}[{w_idx}]", c_arms["permuted_chance_null"], c_arms["permuted_shared_order"])
                if err_pm is not None:
                    return _fail_all(err_pm)
                err_mn = _check_order_matched_null_identity(f"F1.{tag}[{w_idx}]", c_arms["trans_matched_null"])
                if err_mn is not None:
                    return _fail_all(err_mn)
                sfz_dn = float(c_arms["static_full_Z"]["diff_norm"])
                zg_val = float(c_arms["living_frontier_ro"]["z_gap"])
                if not _nested_close(sfz_dn, math.sqrt(24.0) * zg_val, rel_tol=1e-11, abs_tol=1e-15):
                    return _fail_all(f"F1 {tag} row {w_idx}: static_full_Z.diff_norm ({sfz_dn}) != sqrt(24)*z_gap ({math.sqrt(24.0)*zg_val})")
                err_so = _check_shared_onset(f"F1.{tag}[{w_idx}]", c_arms["living_frontier_ro"], c_arms["living_flat_matched_ro"])
                if err_so is not None:
                    return _fail_all(err_so)
                c_row = dict(r)
                c_row["arms"] = c_arms
                canon_dst.append(c_row)
        for w_idx in range(24):
            if float(canon_r1_01[w_idx]["birth_endogenous_tangent"]) != float(canon_r1_005[w_idx]["birth_endogenous_tangent"]):
                return _fail_all(f"F1 row {w_idx}: dt01 vs dt005 birth_endogenous_tangent mismatch")
            # Reconstruct cross-resolution training contrast cosine via pure-multiplicative 60-digit Decimal (closes R14-P0-4)!
            dn01 = float(canon_r1_01[w_idx]["arms"]["living_frontier_ro"]["diff_norm"])
            dn005 = float(canon_r1_005[w_idx]["arms"]["living_frontier_ro"]["diff_norm"])
            ip_tr = float(canon_r1_01[w_idx]["train_contrast_inner_dt01_vs_dt005"])
            err_tc, exp_tc = _canonical_train_contrast_cos(ip_tr, dn01, dn005)
            if err_tc is not None:
                return _fail_all(f"F1 row {w_idx}: {err_tc}")
            got_tc = float(canon_r1_01[w_idx]["train_contrast_cos_dt01_vs_dt005"])
            if (got_tc <= 0.0) != (exp_tc <= 0.0) or not _nested_close(got_tc, exp_tc, rel_tol=1e-12, abs_tol=1e-15):
                return _fail_all(f"F1 row {w_idx}: train_contrast_cos ({got_tc}) disagrees with canonical ({exp_tc})")
            canon_r1_01[w_idx]["train_contrast_cos_dt01_vs_dt005"] = exp_tc

        canon_r2: list[dict[str, Any]] = []
        for w_idx, r in enumerate(r2):
            if not isinstance(r.get("arms"), dict) or set(r["arms"].keys()) != exp_f2_set:
                return _fail_all(f"F2 row {w_idx} arm set mismatch")
            for ak in ("birth_endogenous_tangent", "max_transplant_z_gap", "max_p_hist_donor_gap"):
                if not _is_strict_real(r.get(ak)) or float(r[ak]) < 0.0:
                    return _fail_all(f"F2 row {w_idx}: invalid non-negative audit field {ak}")
            c_arms = {}
            for arm_name, arec in r["arms"].items():
                err, crec = _validate_donor_arm_row(f"F2[{w_idx}].{arm_name}", arec)
                if err is not None or crec is None:
                    return _fail_all(err or "F2 donor validation failed")
                c_arms[arm_name] = crec
            err_dz = _check_donor_static_full_z(f"F2[{w_idx}]", c_arms["static_full_Z"])
            if err_dz is not None:
                return _fail_all(err_dz)
            err_dg = _check_donor_static_gram_zzt(f"F2[{w_idx}]", c_arms["static_gram_ZZt"])
            if err_dg is not None:
                return _fail_all(err_dg)
            err_dzg = _check_static_z_vs_gram_consistency(f"F2[{w_idx}]", c_arms["static_full_Z"], c_arms["static_gram_ZZt"], is_order=False)
            if err_dzg is not None:
                return _fail_all(err_dzg)
            err_dpq = _check_donor_static_pull_q(f"F2[{w_idx}]", c_arms["static_pull_q"])
            if err_dpq is not None:
                return _fail_all(err_dpq)
            err_der = _check_donor_reassigned_derangement(f"F2[{w_idx}]", c_arms["living_frontier_ro"], c_arms["donor_reassigned_null"])
            if err_der is not None:
                return _fail_all(err_der)
            err_dmn = _check_donor_matched_null_identity(f"F2[{w_idx}]", c_arms["trans_matched_null"])
            if err_dmn is not None:
                return _fail_all(err_dmn)
            c_row = dict(r)
            c_row["arms"] = c_arms
            canon_r2.append(c_row)

        canon_r3o: list[dict[str, Any]] = []
        for s_idx, r in enumerate(r3o):
            if not isinstance(r.get("arms"), dict) or set(r["arms"].keys()) != exp_f3o_set:
                return _fail_all(f"F3 order row {s_idx} arm set mismatch")
            for ak in ("birth_endogenous_tangent", "max_transplant_z_gap", "max_p_hist_order_gap"):
                if not _is_strict_real(r.get(ak)) or float(r[ak]) < 0.0:
                    return _fail_all(f"F3 order row {s_idx}: invalid non-negative audit field {ak}")
            c_arms = {}
            for arm_name, arec in r["arms"].items():
                err, crec = _validate_order_arm_row(
                    f"F3.order[{s_idx}].{arm_name}",
                    arec,
                    expect_gates=(arm_name not in _F3_ORDER_NON_GATE_ARMS),
                    expect_cold_unseen=(arm_name == "living_frontier_ro"),
                    expect_lean_ref=(arm_name == "living_frontier_ro"),
                    is_f3=True,
                )
                if err is not None or crec is None:
                    return _fail_all(err or "F3 order validation failed")
                c_arms[arm_name] = crec
            err_sz = _check_order_static_full_z(f"F3.order[{s_idx}]", c_arms["static_full_Z"])
            if err_sz is not None:
                return _fail_all(err_sz)
            err_sg = _check_order_static_gram_zzt(f"F3.order[{s_idx}]", c_arms["static_gram_ZZt"])
            if err_sg is not None:
                return _fail_all(err_sg)
            err_zg = _check_static_z_vs_gram_consistency(f"F3.order[{s_idx}]", c_arms["static_full_Z"], c_arms["static_gram_ZZt"], is_order=True)
            if err_zg is not None:
                return _fail_all(err_zg)
            err_pq = _check_order_static_pull_q(f"F3.order[{s_idx}]", c_arms["static_pull_q"])
            if err_pq is not None:
                return _fail_all(err_pq)
            err_pm = _check_shared_perm_train_history(f"F3.order[{s_idx}]", c_arms["permuted_chance_null"], c_arms["permuted_shared_order"])
            if err_pm is not None:
                return _fail_all(err_pm)
            err_mn = _check_order_matched_null_identity(f"F3.order[{s_idx}]", c_arms["trans_matched_null"])
            if err_mn is not None:
                return _fail_all(err_mn)
            err_so = _check_shared_onset(f"F3.order[{s_idx}]", c_arms["living_frontier_ro"], c_arms["living_flat_matched_ro"])
            if err_so is not None:
                return _fail_all(err_so)
            c_row = dict(r)
            c_row["arms"] = c_arms
            canon_r3o.append(c_row)

        canon_r3d: list[dict[str, Any]] = []
        for s_idx, r in enumerate(r3d):
            if not isinstance(r.get("arms"), dict) or set(r["arms"].keys()) != exp_f3d_set:
                return _fail_all(f"F3 donor row {s_idx} arm set mismatch")
            for ak in ("birth_endogenous_tangent", "max_transplant_z_gap", "max_p_hist_donor_gap"):
                if not _is_strict_real(r.get(ak)) or float(r[ak]) < 0.0:
                    return _fail_all(f"F3 donor row {s_idx}: invalid non-negative audit field {ak}")
            if float(canon_r3o[s_idx]["birth_endogenous_tangent"]) != float(r["birth_endogenous_tangent"]):
                return _fail_all(f"F3 scenario {s_idx}: order vs donor birth_endogenous_tangent mismatch")
            c_arms = {}
            for arm_name, arec in r["arms"].items():
                err, crec = _validate_donor_arm_row(f"F3.donor[{s_idx}].{arm_name}", arec)
                if err is not None or crec is None:
                    return _fail_all(err or "F3 donor validation failed")
                c_arms[arm_name] = crec
            err_dz = _check_donor_static_full_z(f"F3.donor[{s_idx}]", c_arms["static_full_Z"])
            if err_dz is not None:
                return _fail_all(err_dz)
            err_dg = _check_donor_static_gram_zzt(f"F3.donor[{s_idx}]", c_arms["static_gram_ZZt"])
            if err_dg is not None:
                return _fail_all(err_dg)
            err_dzg = _check_static_z_vs_gram_consistency(f"F3.donor[{s_idx}]", c_arms["static_full_Z"], c_arms["static_gram_ZZt"], is_order=False)
            if err_dzg is not None:
                return _fail_all(err_dzg)
            err_dpq = _check_donor_static_pull_q(f"F3.donor[{s_idx}]", c_arms["static_pull_q"])
            if err_dpq is not None:
                return _fail_all(err_dpq)
            err_dmn = _check_donor_matched_null_identity(f"F3.donor[{s_idx}]", c_arms["trans_matched_null"])
            if err_dmn is not None:
                return _fail_all(err_dmn)
            c_row = dict(r)
            c_row["arms"] = c_arms
            canon_r3d.append(c_row)

        # 3. Enforce Strict Birth Threshold on EVERY Row & Reconstruct ALL Maxima/Summaries/Contrasts STRICTLY on Canonical Rows!
        all_f1_births = [float(r["birth_endogenous_tangent"]) for r in (canon_r1_01 + canon_r1_005)]
        all_f2_births = [float(r["birth_endogenous_tangent"]) for r in canon_r2]
        all_f3_births = [float(r["birth_endogenous_tangent"]) for r in (canon_r3o + canon_r3d)]
        if any(not (0.0 <= b < 2e-6) for b in (all_f1_births + all_f2_births + all_f3_births)):
            return _fail_all("Individual row birth equilibrium residual outside [0, 2e-6)")
        f1_birth_max = float(max(all_f1_births))
        f2_birth_max = float(max(all_f2_births))
        f3_birth_max = float(max(all_f3_births))
        if not (
            _is_strict_real(f1.get("birth_max_endogenous_tangent"))
            and _is_strict_real(f2.get("birth_max_endogenous_tangent"))
            and _is_strict_real(f3.get("birth_max_endogenous_tangent"))
            and 0.0 <= float(f1["birth_max_endogenous_tangent"]) < 2e-6
            and 0.0 <= float(f2["birth_max_endogenous_tangent"]) < 2e-6
            and 0.0 <= float(f3["birth_max_endogenous_tangent"]) < 2e-6
            and _nested_close(f1["birth_max_endogenous_tangent"], f1_birth_max)
            and _nested_close(f2["birth_max_endogenous_tangent"], f2_birth_max)
            and _nested_close(f3["birth_max_endogenous_tangent"], f3_birth_max)
        ):
            return _fail_all("Top-level birth_max_endogenous_tangent invalid or disagrees with per-row values")

        f1_trans_z_max = float(max(float(r["max_transplant_z_gap"]) for r in (canon_r1_01 + canon_r1_005)))
        f1_p_hist_max = float(max(float(r["max_p_hist_ab_ba_comm_gap"]) for r in (canon_r1_01 + canon_r1_005)))
        f1_null_max = float(max(float(r["arms"]["trans_matched_null"]["diff_norm"]) for r in (canon_r1_01 + canon_r1_005)))
        f1_reversals_rec = sum(1 for r in canon_r1_01 if float(r["train_contrast_cos_dt01_vs_dt005"]) <= 0.0)
        f1_cov_rec = {
            "dt01": {
                "reflection_max_err": float(max(float(r["conditional_cov"]["reflection_max_err"]) for r in canon_r1_01)),
                "proper_rot_max_err": float(max(float(r["conditional_cov"]["proper_rot_max_err"]) for r in canon_r1_01)),
                "trajectories_checked_per_transform": sum(int(r["conditional_cov"]["trajectories_checked_per_transform"]) for r in canon_r1_01),
            },
            "dt005": {
                "reflection_max_err": float(max(float(r["conditional_cov"]["reflection_max_err"]) for r in canon_r1_005)),
                "proper_rot_max_err": float(max(float(r["conditional_cov"]["proper_rot_max_err"]) for r in canon_r1_005)),
                "trajectories_checked_per_transform": sum(int(r["conditional_cov"]["trajectories_checked_per_transform"]) for r in canon_r1_005),
            },
        }
        f2_trans_z_max = float(max(float(r["max_transplant_z_gap"]) for r in canon_r2))
        f2_p_hist_max = float(max(float(r["max_p_hist_donor_gap"]) for r in canon_r2))
        f3_p_hist_ord_max = float(max(float(r["max_p_hist_order_gap"]) for r in canon_r3o))
        f3_p_hist_don_max = float(max(float(r["max_p_hist_donor_gap"]) for r in canon_r3d))
        f3_trans_z_max = float(max(float(r["max_transplant_z_gap"]) for r in (canon_r3o + canon_r3d)))
        f3_null_max = float(max(float(r["arms"]["trans_matched_null"]["diff_norm"]) for r in canon_r3o))

        for label, got, rec_val in (
            ("f1.max_transplant_z_gap", f1.get("max_transplant_z_gap"), f1_trans_z_max),
            ("f1.max_p_hist_ab_ba_comm_gap", f1.get("max_p_hist_ab_ba_comm_gap"), f1_p_hist_max),
            ("f1.max_matched_null_diff_norm", f1.get("max_matched_null_diff_norm"), f1_null_max),
            ("f2.max_transplant_z_gap", f2.get("max_transplant_z_gap"), f2_trans_z_max),
            ("f2.max_p_hist_donor_gap", f2.get("max_p_hist_donor_gap"), f2_p_hist_max),
            ("f3.max_p_hist_order_gap", f3.get("max_p_hist_order_gap"), f3_p_hist_ord_max),
            ("f3.max_p_hist_donor_gap", f3.get("max_p_hist_donor_gap"), f3_p_hist_don_max),
            ("f3.max_transplant_z_gap", f3.get("max_transplant_z_gap"), f3_trans_z_max),
            ("f3.max_matched_null_diff_norm", f3.get("max_matched_null_diff_norm"), f3_null_max),
        ):
            if not _is_strict_real(got) or float(got) < 0.0 or not _nested_close(got, rec_val):
                return _fail_all(f"{label} disagrees with raw rows")

        cov_sup = f1.get("conditional_post_birth_cov")
        if (
            not isinstance(cov_sup, dict)
            or not _nested_close(cov_sup, f1_cov_rec)
            or float(cov_sup["dt01"]["reflection_max_err"]) < 0.0
            or float(cov_sup["dt01"]["proper_rot_max_err"]) < 0.0
            or float(cov_sup["dt005"]["reflection_max_err"]) < 0.0
            or float(cov_sup["dt005"]["proper_rot_max_err"]) < 0.0
        ):
            return _fail_all("f1.conditional_post_birth_cov invalid or disagrees with per-world conditional_cov rows")
        if (
            not _is_strict_int(f1.get("resolution_train_contrast_reversals_dt01_vs_dt005"))
            or f1["resolution_train_contrast_reversals_dt01_vs_dt005"] != f1_reversals_rec
        ):
            return _fail_all("f1.resolution_train_contrast_reversals_dt01_vs_dt005 disagrees with per-world train cosines")

        s1 = _aggregate_f1_summary(canon_r1_01)
        s1f = _aggregate_f1_summary(canon_r1_005)
        blocks_rec = _compute_f1_blocks(canon_r1_01, canon_r1_005)
        flips_rec = _compute_f1_heldout_flips(canon_r1_01, canon_r1_005)
        c1 = _compute_f1_contrasts(canon_r1_01)
        s2 = _aggregate_f2_summary(canon_r2)
        c2 = _compute_f2_contrasts(canon_r2)
        s3o = _aggregate_f3_order_summary(canon_r3o)
        s3d = _aggregate_f3_donor_summary(canon_r3d)
        c3 = _compute_f3_contrasts(canon_r3o, canon_r3d)

        if len(c1) != 11 or len(c2) != 11 or len(c3) != 7:
            return _fail_all("Unexpected Holm family size")
        if not _nested_close(f1.get("summary_dt01"), s1):
            return _fail_all("f1.summary_dt01 disagrees with per_world_dt01 rows")
        if not _nested_close(f1.get("summary_dt005"), s1f):
            return _fail_all("f1.summary_dt005 disagrees with per_world_dt005 rows")
        if not _nested_close(f1.get("blocks"), blocks_rec):
            return _fail_all("f1.blocks disagrees with per_world rows")
        if (
            not _is_strict_int(f1.get("resolution_heldout_decision_flips_dt01_vs_dt005"))
            or f1["resolution_heldout_decision_flips_dt01_vs_dt005"] != flips_rec
        ):
            return _fail_all("f1.resolution_heldout_decision_flips disagrees with per_world decision vectors")
        if not _nested_close(f1.get("paired_contrasts_holm"), c1):
            return _fail_all("f1.paired_contrasts_holm disagrees with per_world_dt01 rows")
        if not _nested_close(f2.get("summary"), s2):
            return _fail_all("f2.summary disagrees with per_world rows")
        if not _nested_close(f2.get("paired_contrasts_holm"), c2):
            return _fail_all("f2.paired_contrasts_holm disagrees with per_world rows")
        if not _nested_close(f3.get("order_summary"), s3o):
            return _fail_all("f3.order_summary disagrees with per_scenario_order rows")
        if not _nested_close(f3.get("donor_summary"), s3d):
            return _fail_all("f3.donor_summary disagrees with per_scenario_donor rows")
        if not _nested_close(f3.get("paired_contrasts_holm"), c3):
            return _fail_all("f3.paired_contrasts_holm disagrees with per_scenario rows")

        # 4. Evaluate Every Pre-Registered Hypothesis STRICTLY on Reconstructed Summaries, Contrasts & Maxima!
        h1a = bool(
            s1["living_frontier_ro"]["blind_sep_count"] >= 20
            and s1f["living_frontier_ro"]["blind_sep_count"] >= 20
            and blocks_rec["block1_dt01_living_sep"] >= 10
            and blocks_rec["block2_dt01_living_sep"] >= 10
            and blocks_rec["block1_dt005_living_sep"] >= 10
            and blocks_rec["block2_dt005_living_sep"] >= 10
            and flips_rec == 0
            and f1_reversals_rec == 0
            and s1["living_frontier_ro"]["gate_individual_total"] == 48
            and s1f["living_frontier_ro"]["gate_individual_total"] == 48
            and s1["living_frontier_ro"]["matrix_gate_individual_count"] >= 36
            and s1["living_frontier_ro"]["cue_response_gate_individual_count"] >= 30
            and s1f["living_frontier_ro"]["matrix_gate_individual_count"] >= 36
            and s1f["living_frontier_ro"]["cue_response_gate_individual_count"] >= 30
            and s1["frozen_dormant_K"]["gate_individual_total"] == 48
            and s1f["frozen_dormant_K"]["gate_individual_total"] == 48
            and s1["frozen_norm_matched_K"]["gate_individual_total"] == 48
            and s1f["frozen_norm_matched_K"]["gate_individual_total"] == 48
            and s1["frozen_dormant_K"]["matrix_gate_individual_count"] == 0
            and s1["frozen_dormant_K"]["cue_response_gate_individual_count"] == 0
            and s1f["frozen_dormant_K"]["matrix_gate_individual_count"] == 0
            and s1f["frozen_dormant_K"]["cue_response_gate_individual_count"] == 0
            and s1["frozen_norm_matched_K"]["matrix_gate_individual_count"] == 0
            and s1["frozen_norm_matched_K"]["cue_response_gate_individual_count"] == 0
            and s1f["frozen_norm_matched_K"]["matrix_gate_individual_count"] == 0
            and s1f["frozen_norm_matched_K"]["cue_response_gate_individual_count"] == 0
            and _wilcoxon_favorable_pass(c1["frontier_vs_froz_dorm_diff"], expected_n=24)
            and _wilcoxon_favorable_pass(c1["frontier_vs_froz_norm_diff"], expected_n=24)
            and _wilcoxon_favorable_pass(c1["frontier_vs_froz_chiral_diff"], expected_n=24)
            and _wilcoxon_favorable_pass(c1["frontier_vs_froz_norm_scmargin"], expected_n=24)
            and _wilcoxon_favorable_pass(c1["frontier_vs_perm_chance_scmargin"], expected_n=24)
            and _wilcoxon_favorable_pass(c1["frontier_vs_perm_chance_snr"], expected_n=24)
            and _wilcoxon_favorable_pass(c1["frontier_vs_static_gram_scmargin"], expected_n=24)
            and _wilcoxon_favorable_pass(c1["frontier_vs_static_pull_scmargin"], expected_n=24)
        )
        h1b = bool(
            f1_trans_z_max == 0.0
            and f1_p_hist_max < 1e-11
            and f1_null_max < 1e-12
            and s1["trans_matched_null"]["blind_sep_count"] == 0
            and s1f["trans_matched_null"]["blind_sep_count"] == 0
            and s1["trans_KA_only"]["blind_sep_count"] >= 16
            and s1f["trans_KA_only"]["blind_sep_count"] >= 16
            and s1["trans_KA_only"]["matrix_gate_individual_count"] >= 28
            and _wilcoxon_favorable_pass(c1["transKA_vs_froz_norm_diff"], expected_n=24)
            and _wilcoxon_favorable_pass(c1["transKA_vs_trace_only_diff"], expected_n=24)
        )
        h1c = bool(_wilcoxon_favorable_pass(c1["frontier_vs_flat_matched_diff"], expected_n=24))

        def _resolution_onset_and_null_ok(lf_res: dict[str, Any]) -> bool:
            return bool(
                lf_res["false_cold_matrix"] == 0
                and lf_res["false_cold_cue_response"] == 0
                and lf_res["false_unseen_matrix"] == 0
                and lf_res["false_unseen_cue_response"] == 0
                and lf_res["false_ood_matrix"] <= 1
                and lf_res["false_ood_cue_response"] <= 1
                and lf_res["onset_total_probes"] == 96
                and lf_res["onset_valid_probes"] == 96
                and lf_res["onset_multiview_cv_probes"] == 96
                and lf_res["pooled_median_raw_cos"] is not None and lf_res["pooled_median_raw_cos"] >= 0.99999
                and lf_res["max_fitted_plane_ratio_residual"] is not None and lf_res["max_fitted_plane_ratio_residual"] <= 1e-8
                and lf_res["max_heldout_third_site_err"] is not None and lf_res["max_heldout_third_site_err"] <= 1e-8
                and lf_res.get("max_lean_reference_bound") is not None and lf_res["max_lean_reference_bound"] <= 1e-8
                and bool(lf_res.get("all_pairs_satisfy_lean_bound", False))
            )

        h1d = bool(
            _resolution_onset_and_null_ok(s1["living_frontier_ro"])
            and _resolution_onset_and_null_ok(s1f["living_frontier_ro"])
            and f1_cov_rec["dt01"]["trajectories_checked_per_transform"] == 96
            and f1_cov_rec["dt005"]["trajectories_checked_per_transform"] == 96
            and f1_cov_rec["dt01"]["reflection_max_err"] <= 1e-11
            and f1_cov_rec["dt01"]["proper_rot_max_err"] <= 1e-11
            and f1_cov_rec["dt005"]["reflection_max_err"] <= 1e-11
            and f1_cov_rec["dt005"]["proper_rot_max_err"] <= 1e-11
        )

        h2a = bool(
            s2["living_frontier_ro"]["total_abstentions"] == 0
            and s2["living_frontier_ro"]["total_prototype_failures"] == 0
            and s2["living_frontier_ro"]["mean_clean_acc"] >= 0.80
            and s2["living_frontier_ro"]["mean_fixed_noisy_acc"] >= 0.75
            and _wilcoxon_favorable_pass(c2["frontier_vs_froz_dorm_margin"], expected_n=24)
            and _wilcoxon_favorable_pass(c2["frontier_vs_froz_norm_margin"], expected_n=24)
            and _wilcoxon_favorable_pass(c2["frontier_vs_perm_null_margin"], expected_n=24)
            and _wilcoxon_favorable_pass(c2["frontier_vs_reassigned_margin"], expected_n=24)
            and _wilcoxon_favorable_pass(c2["frontier_vs_static_fullZ_margin"], expected_n=24)
            and _wilcoxon_favorable_pass(c2["frontier_vs_static_gram_margin"], expected_n=24)
            and _wilcoxon_favorable_pass(c2["frontier_vs_froz_chiral_fixed_noisy_acc"], expected_n=24)
        )
        h2b = bool(
            f2_trans_z_max == 0.0
            and f2_p_hist_max < 1e-11
            and s2["trans_matched_null"]["mean_clean_acc"] <= 0.30
            and abs(s2["trans_matched_null"]["median_cosine_margin"]) < 1e-12
            and abs(s2["trans_matched_null"]["median_centered_net_donor_separation"]) < 1e-12
            and s2["trans_KA_only"]["total_abstentions"] == 0
            and s2["trans_KA_only"]["total_prototype_failures"] == 0
            and s2["trans_KA_only"]["mean_clean_acc"] >= 0.70
            and _wilcoxon_favorable_pass(c2["transKA_vs_froz_norm_margin"], expected_n=24)
            and _wilcoxon_favorable_pass(c2["transKA_vs_static_gram_margin"], expected_n=24)
            and _wilcoxon_favorable_pass(c2["symCLR_vs_froz_norm_margin"], expected_n=24)
        )
        h2c = bool(
            s2["living_frontier_ro"]["total_abstentions"] == 0
            and s2["living_frontier_ro"]["total_prototype_failures"] == 0
            and s2["living_flat_matched_ro"]["total_abstentions"] == 0
            and s2["living_flat_matched_ro"]["total_prototype_failures"] == 0
            and _wilcoxon_favorable_pass(c2["frontier_vs_flat_matched_centered_net_sep"], expected_n=24)
        )

        lf3o = s3o["living_frontier_ro"]
        h3 = bool(
            f3_p_hist_ord_max < 1e-11
            and f3_p_hist_don_max < 1e-11
            and f3_trans_z_max == 0.0
            and f3_null_max < 1e-12
            and lf3o["blind_sep_count"] >= 12
            and s3d["living_frontier_ro"]["total_abstentions"] == 0
            and s3d["living_frontier_ro"]["total_prototype_failures"] == 0
            and s3d["living_flat_matched_ro"]["total_abstentions"] == 0
            and s3d["living_flat_matched_ro"]["total_prototype_failures"] == 0
            and s3d["living_frontier_ro"]["mean_clean_acc"] >= 0.60
            and lf3o["false_cold_matrix"] == 0
            and lf3o["false_cold_cue_response"] == 0
            and lf3o["false_unseen_oov_matrix"] == 0
            and lf3o["false_unseen_oov_cue_response"] == 0
            and lf3o["onset_total_probes"] == 64
            and lf3o["onset_valid_probes"] == 64
            and lf3o["onset_multiview_cv_probes"] == 64
            and lf3o["pooled_median_raw_cos"] is not None and lf3o["pooled_median_raw_cos"] >= 0.99999
            and lf3o.get("max_lean_reference_bound") is not None and lf3o["max_lean_reference_bound"] <= 1e-8
            and bool(lf3o.get("all_pairs_satisfy_lean_bound", False))
            and _wilcoxon_favorable_pass(c3["prose_ord_frontier_vs_froz_norm_diff"], expected_n=16)
            and _wilcoxon_favorable_pass(c3["prose_ord_frontier_vs_perm_scmargin"], expected_n=16)
            and _wilcoxon_favorable_pass(c3["prose_donor_frontier_vs_froz_norm_margin"], expected_n=16)
            and _wilcoxon_favorable_pass(c3["prose_donor_frontier_vs_perm_margin"], expected_n=16)
            and _wilcoxon_favorable_pass(c3["prose_donor_frontier_vs_static_fullZ_margin"], expected_n=16)
            and _wilcoxon_favorable_pass(c3["prose_donor_frontier_vs_static_gram_margin"], expected_n=16)
            and _wilcoxon_favorable_pass(c3["prose_donor_frontier_vs_flat_matched_centered_net_sep"], expected_n=16)
        )

        verdicts = {
            "H1a_living_order_and_both_gates": h1a,
            "H1b_isolated_KA_transplant": h1b,
            "H1c_unconfounded_readout_nonsmearing_order": h1c,
            "H1d_purity_frame_cv_zero_false": h1d,
            "H2a_matched_unigram_relational_donors": h2a,
            "H2b_isolated_transplants_and_symCLR_donors": h2b,
            "H2c_unconfounded_readout_nonsmearing_donor": h2c,
            "H3_heldout_natural_prose_stream": h3,
        }
        return {
            "mode": "confirmatory",
            "universal_integrity_ok": True,
            "integrity_failure_reason": None,
            "all_passed": all(verdicts.values()),
            "passed_count": sum(int(v) for v in verdicts.values()),
            "total_hypotheses": len(verdicts),
            "verdicts": verdicts,
        }
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
        return _fail_all(f"Malformed confirmatory structure: {exc}")


def _strip_timing_for_replay(fam_dict: dict[str, Any]) -> dict[str, Any]:
    out = dict(fam_dict)
    out.pop("elapsed_s", None)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Living ZeroNN Perturbation Sensor Benchmark (v15)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Run 2-seed dry run + full dry-run replay parity")
    mode.add_argument("--confirmatory", action="store_true", help="Run full locked pre-registered confirmatory benchmark")
    parser.add_argument("--allow-dirty", action="store_true", help="Allowed ONLY in --dry-run; strictly rejected in --confirmatory")
    args = parser.parse_args()

    if args.confirmatory and args.allow_dirty:
        raise RuntimeError("--allow-dirty is strictly forbidden in --confirmatory mode!")

    t_start = time.perf_counter()
    seed_audit_pre = _verify_seed_disjointness()
    git_prov_pre = _git_provenance(require_head_blob_match=bool(args.confirmatory))
    hashes_pre = _collect_source_hashes()

    f1_seeds = CONF_F1_SEEDS if args.confirmatory else DRY_RUN_F1_SEEDS
    f2_seeds = CONF_F2_SEEDS if args.confirmatory else DRY_RUN_F2_SEEDS
    f3_seeds = CONF_F3_SEEDS if args.confirmatory else DRY_RUN_F3_SEEDS
    f3_split = "confirmatory" if args.confirmatory else "dry"

    f1 = run_family1(f1_seeds)
    f2 = run_family2(f2_seeds)
    f3 = run_family3(f3_seeds, split=f3_split)
    verdicts = evaluate_preregistered_verdicts(f1, f2, f3, is_confirmatory=bool(args.confirmatory))

    rep_f1_seeds = f1_seeds if (not args.confirmatory) else (f1_seeds[0],)
    rep_f2_seeds = f2_seeds if (not args.confirmatory) else (f2_seeds[0],)
    rep_f3_seeds = f3_seeds if (not args.confirmatory) else (f3_seeds[0],)
    f1_rep = run_family1(rep_f1_seeds)
    f2_rep = run_family2(rep_f2_seeds)
    f3_rep = run_family3(rep_f3_seeds, split=f3_split)
    if not args.confirmatory:
        _check(
            json.dumps(_strip_timing_for_replay(f1), sort_keys=True) == json.dumps(_strip_timing_for_replay(f1_rep), sort_keys=True),
            "Full dry-run Family 1 replay parity FAILED!",
        )
        _check(
            json.dumps(_strip_timing_for_replay(f2), sort_keys=True) == json.dumps(_strip_timing_for_replay(f2_rep), sort_keys=True),
            "Full dry-run Family 2 replay parity FAILED!",
        )
        _check(
            json.dumps(_strip_timing_for_replay(f3), sort_keys=True) == json.dumps(_strip_timing_for_replay(f3_rep), sort_keys=True),
            "Full dry-run Family 3 replay parity FAILED!",
        )
    else:
        _check(
            json.dumps(f1["per_world_dt01"][0], sort_keys=True) == json.dumps(f1_rep["per_world_dt01"][0], sort_keys=True)
            and json.dumps(f1["per_world_dt005"][0], sort_keys=True) == json.dumps(f1_rep["per_world_dt005"][0], sort_keys=True)
            and json.dumps(f2["per_world"][0], sort_keys=True) == json.dumps(f2_rep["per_world"][0], sort_keys=True)
            and json.dumps(f3["per_scenario_order"][0], sort_keys=True) == json.dumps(f3_rep["per_scenario_order"][0], sort_keys=True)
            and json.dumps(f3["per_scenario_donor"][0], sort_keys=True) == json.dumps(f3_rep["per_scenario_donor"][0], sort_keys=True),
            "Confirmatory 3-family replay parity FAILED!",
        )

    hashes_post = _collect_source_hashes()
    seed_audit_post = _verify_seed_disjointness()
    _check(hashes_pre == hashes_post, "Source file mutation detected during execution!")
    _check(seed_audit_pre == seed_audit_post, "Seed manifest mutation detected during execution!")
    git_prov_post = _git_provenance(require_head_blob_match=bool(args.confirmatory))
    _check(git_prov_pre["git_head"] == git_prov_post["git_head"], "Git HEAD changed during execution!")
    if args.confirmatory:
        _check(not git_prov_post["git_dirty_at_run"], "Git working tree became dirty during confirmatory execution!")

    utc_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    pre_bundle_hash = _sha256_bytes(
        json.dumps({"hashes": hashes_pre, "seeds": seed_audit_pre["seed_manifest_sha256"]}, sort_keys=True).encode("ascii")
    )

    audit_coverage_manifest = {
        "family1_order": {
            "resolutions": [0.1, 0.05],
            "n_worlds": len(f1_seeds),
            "arms_dt01": sorted(f1["summary_dt01"].keys()),
            "arms_dt005": sorted(f1["summary_dt005"].keys()),
            "orders_per_world": ["AB", "BA"],
            "replicates_per_order": 2,
            "conditional_frame_cov_transforms": ["householder_reflection_det_neg1", "proper_rotation_det_pos1"],
            "conditional_frame_cov_scope": "all_worlds_all_orders_all_replicates_both_resolutions_dt01_dt005",
            "independent_birth_solve_audit_transforms": ["householder_reflection_det_neg1", "proper_rotation_det_pos1"],
            "independent_birth_solve_audit_scope": "all_worlds_AB_rep1_dt01",
            "noise_curve_scope": "all_worlds_all_orders_all_replicates_dt01",
        },
        "family2_relational_donors": {
            "resolutions": [0.1],
            "n_worlds": len(f2_seeds),
            "arms": sorted(f2["summary"].keys()),
            "donors_per_world": 4,
            "replicates_per_donor": 2,
        },
        "family3_heldout_prose": {
            "split": f3_split,
            "resolutions": [0.1],
            "n_scenarios": len(f3_seeds),
            "order_arms": sorted(f3["order_summary"].keys()),
            "donor_arms": sorted(f3["donor_summary"].keys()),
        },
    }

    receipt = {
        "schema_version": "living_zeronn_perturbation_v15",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "mode": "confirmatory" if args.confirmatory else "dry_run",
        "utc_timestamp": utc_stamp,
        "locked_config": asdict(LivingSensorConfig()),
        "provenance": {
            **git_prov_post,
            **hashes_pre,
            "pre_run_bundle_sha256": pre_bundle_hash,
            "pre_post_hashes_identical": True,
            "pre_post_seed_manifest_identical": True,
            "numpy_version": np.__version__,
            "python_version": sys.version.split()[0],
            "optimize_flag": int(sys.flags.optimize),
            "seed_disjointness": seed_audit_post,
            "audit_coverage_manifest": audit_coverage_manifest,
            "replay_parity_scope": (
                "all_dry_run_seeds_f1_2res_f2_f3_dt01"
                if not args.confirmatory
                else "first_seed_f1_2res_f2_f3_dt01"
            ),
            "bit_exact_replay_verified": True,
        },
        "compute": {
            "total_elapsed_s": round(time.perf_counter() - t_start, 3),
            **_rss_info(),
        },
        "verdicts": verdicts,
        "family1_order": f1,
        "family2_relational_donors": f2,
        "family3_heldout_prose": f3,
    }

    payload = json.dumps(receipt, sort_keys=True, allow_nan=False, indent=2) + "\n"
    _check_zero_local_paths(payload)

    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    prefix = "living_zeronn_confirmatory" if args.confirmatory else "living_zeronn_dry_run"
    out_name = f"{prefix}_{utc_stamp}_{pre_bundle_hash[:12]}.json"
    out_path = RECEIPTS_DIR / out_name
    with out_path.open("x", encoding="utf-8") as fh:
        fh.write(payload)

    digest = _sha256_file(out_path)
    sha_path = RECEIPTS_DIR / f"{out_name}.sha256"
    with sha_path.open("x", encoding="utf-8") as fh:
        fh.write(f"{digest}  {out_name}\n")

    print(f"Saved {out_path.relative_to(ROOT)} | sha256={digest}")
    print(f"Elapsed: {receipt['compute']['total_elapsed_s']}s | Peak RSS: {receipt['compute']['peak_rss_gb']} GB")
    print("Verdicts:", json.dumps(verdicts, indent=2))


if __name__ == "__main__":
    main()
