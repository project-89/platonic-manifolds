#!/usr/bin/env python3
"""
Phase 9 Open-Bench Falsification Driver — Blank-Slate Unseen-Synonym Reversing Chain (`BS-USRC`)
(`experiments/phase9_pure_geometric_bs_usrc/exp_phase9_bs_usrc_falsifier.py`).

Tests the Pure Continuous Geometric ZeroNN Substrate (`zero_nn.pure_geometric_substrate`, ZERO
pair-count tables, ZERO `W_dir`, ZERO `bi_cnt`/`tri_cnt`, ZERO frozen corpus priors, `V = 0` start)
across `N = 16` independent worlds (`workers=1`, deterministic exhaustive `2^16 = 65,536` exact
paired sign-flip permutation p-values + Holm-Bonferroni correction at familywise `alpha = 0.01`):

  - **Gate A (Zero Count Crutches & Live State Transplant):**
      1. Automated AST + live-instance state purity check (`audit_pure_geometric_substrate_purity`)
         confirming ZERO pair-count/n-gram tables in code or live organism state.
      2. Live state transplant moves `100%` of non-tie predictions with the living state (`0`-bit donor
         immutability).
  - **Gate B (Pure Geometry Beats BOTH Frozen Body AND External Exact `bi_cnt`/`tri_cnt` Count Cache):**
      1. Strictly `0`-count unseen-synonym reversed pairs (`exact_bigram_count == 0` and
         `exact_trigram_count == 0` verified on every probe!).
      2. Pure geometric substrate beats `frozen_body` (`dK/dt = 0, dA/dt = 0`), external exact
         `bi_cnt`/`tri_cnt` count cache, and ungated two-way (`R-U4` lock-in) on unseen reversals!
      3. Two-way surprise-gated retains `>= 70%` directional role mass across `50`-tick quiet silence
         (beating one-way `alpha_s2f = 0`).
      4. Universal invariants on all `16/16` worlds: mid-stream `det(Q) = -1` reflection (`<= 1e-11`),
         exact zero-sum conservation (`|sum Delta K| <= 1e-12`), `0`-bit `ReafferentCut`, disposable-clone
         Betti-Onsager reversal flip (`0`-bit parent immutability), and ALL `5/5` individual channel cuts
         shifting real non-tie streaming decisions (`>= 5.0%`) with `0`-bit exact restore!
  - **Gate C (Exact Analytical Ceiling & Paired Power Calculation):**
      - Exact analytical ceilings (`frozen = ln(24) = 3.1781 nats`, `count_cache >= 3.1781 nats`,
        `pure_geo_role_ceiling = ln(4) = 1.3863 nats`, `headroom = ln(6) = 1.7918 nats = 6.0x` lift),
        Bonferroni critical quantiles `z*` & `t*_{15, alpha/6}`, observed Cohen's `d`, and simultaneous
        lower bounds across all `6/6` primary tests!

Runtime Purity:
  - Python stdlib + NumPy ONLY (ZERO `scipy`, ZERO ML/DL, ZERO `pickle`, ZERO bare `assert`).
  - Strictly `workers=1`, bit-exact across `python3` and `python3 -O`, zero workstation path leaks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Optional, Sequence

import numpy as np

_SCRIPT_PATH = Path(__file__).resolve()
_EXP_DIR = _SCRIPT_PATH.parent
_REPO_ROOT = _EXP_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from zero_nn.pure_geometric_substrate import (
    RUST_U7_FP_KERNEL_SPEC,
    PureGeometricConfig,
    PureGeometricZeroNNSubstrate,
    audit_pure_geometric_substrate_purity,
)
from zero_nn.path_hygiene import verify_zero_path_leaks

DEFAULT_RECEIPT_PATH = _EXP_DIR / "receipts" / "phase9_bs_usrc_falsifier_receipt.json"

N_ROLES: int = 6
N_SYNONYMS: int = 4
VOCAB_SIZE: int = N_ROLES * N_SYNONYMS  # 24
N_WORLDS: int = 16
FAMILYWISE_ALPHA: float = 0.01
N_PRIMARY_TESTS: int = 6
SILENCE_TICKS: int = 50

BUNDLE_REL_PATHS: tuple[str, ...] = (
    "zero_nn/living_perturbation_sensor.py",
    "zero_nn/pure_geometric_substrate.py",
    "tests/test_pure_geometric_substrate.py",
    "experiments/phase9_pure_geometric_bs_usrc/exp_phase9_bs_usrc_falsifier.py",
)

CHANNEL_CUTS: tuple[str, ...] = (
    "cut_transport_u",
    "cut_chiral_a",
    "cut_symmetric_k",
    "cut_context_r",
    "cut_cavity_psi",
)


def _require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise ValueError(msg)


def _check_all_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_all_finite(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        _require(math.isfinite(obj), f"Non-finite float at {path}: {obj}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_bundle_manifest() -> tuple[dict[str, str], str]:
    manifest: dict[str, str] = {}
    h = hashlib.sha256()
    for rel in BUNDLE_REL_PATHS:
        p = _REPO_ROOT / rel
        _require(p.is_file(), f"Missing bundle file: {rel}")
        dig = _sha256_file(p)
        manifest[rel] = dig
        h.update(f"{rel}:{dig}\n".encode("ascii"))
    return manifest, h.hexdigest()


def get_git_info() -> dict[str, Any]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True).strip()
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=_REPO_ROOT, text=True).strip()
    porcelain = subprocess.check_output(["git", "status", "--porcelain"], cwd=_REPO_ROOT, text=True).strip()
    return {"git_head": head, "git_branch": branch, "git_clean": (len(porcelain) == 0)}


def _tok_id(role: int, sub: int) -> int:
    return int(role) * N_SYNONYMS + int(sub)


def _role_of(tid: str | int) -> int:
    return int(tid) // N_SYNONYMS


def _make_haar_reflection(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    ds = np.sign(np.diag(r))
    ds[ds == 0.0] = 1.0
    q = q * ds[None, :]
    if float(np.linalg.det(q)) > 0.0:
        q[:, 0] *= -1.0
    return np.ascontiguousarray(q, dtype=np.float64)


# ---------------------------------------------------------------------------
# Pure Stdlib Exact Statistical Helpers (Zero `scipy`!)
# ---------------------------------------------------------------------------


def _norm_ppf(p: float) -> float:
    """Exact inverse standard normal CDF via bisection on `0.5 * erfc(-x / sqrt(2))`."""
    _require(0.0 < p < 1.0, f"p={p} out of (0, 1)")
    lo, hi = -10.0, 10.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        cdf = 0.5 * math.erfc(-mid / math.sqrt(2.0))
        if cdf < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _student_t_upper_tail(t_val: float, df: int) -> float:
    """Exact one-sided upper-tail probability P(T_df >= t_val) via Simpson numerical integration."""
    if t_val <= 0.0:
        return 0.5
    # Integrate density from 0 to t_val using fine composite Simpson rule (exact to < 1e-11 for df=15!)
    c = math.exp(math.lgamma(0.5 * (df + 1)) - math.lgamma(0.5 * df)) / math.sqrt(df * math.pi)
    n_seg = 4000
    h = float(t_val) / float(n_seg)
    s = 0.0
    for i in range(n_seg + 1):
        x = i * h
        fx = c * ((1.0 + (x * x) / float(df)) ** (-0.5 * (df + 1)))
        w = 1.0 if (i == 0 or i == n_seg) else (4.0 if (i % 2 == 1) else 2.0)
        s += w * fx
    integral_0_to_t = s * h / 3.0
    return max(0.0, 0.5 - integral_0_to_t)


def _student_t_ppf_upper(alpha_one_sided: float, df: int) -> float:
    """Exact critical t*_{df, alpha} satisfying P(T_df >= t*) = alpha_one_sided."""
    lo, hi = 0.0, 25.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if _student_t_upper_tail(mid, df) > alpha_one_sided:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def exact_exhaustive_signflip_pvalue(diffs: Sequence[float]) -> float:
    """
    Exact exhaustive 2^N one-sided paired sign-flip permutation p-value (`H1: mean(diffs) > 0`),
    zero Monte Carlo noise! For N = 16, enumerates all 65,536 sign assignments deterministically.
    """
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    _require(1 <= n <= 18, f"Expected 1 <= N <= 18 for exact exhaustive enumeration, got {n}")
    obs_sum = float(np.sum(arr))
    # Generate all 2^n sign vectors in {-1, +1}^n
    idx = np.arange(1 << n, dtype=np.uint32)
    bits = ((idx[:, None] >> np.arange(n, dtype=np.uint32)[None, :]) & 1).astype(np.float64)
    signs = 2.0 * bits - 1.0
    perm_sums = signs @ arr
    n_ge = int(np.sum(perm_sums >= obs_sum - 1e-12))
    return float(n_ge) / float(1 << n)


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    """Exact Holm-Bonferroni step-down adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        val = min(1.0, float(p) * float(m - rank))
        running_max = max(running_max, val)
        adj[name] = running_max
    return adj


# ---------------------------------------------------------------------------
# External Competitor Baseline ONLY (NEVER Inside `zero_nn/pure_geometric_substrate.py`!)
# ---------------------------------------------------------------------------


class ExternalExactNgramCountCache:
    """
    External competitor baseline for Gate B: exact word-pair (`bi_cnt`) + trigram (`tri_cnt`)
    count cache with Laplace/Lidstone smoothing (`alpha = 0.25`). Lives STRICTLY inside this
    benchmark harness to prove that exact surface n-gram counting fails on `0`-count unseen
    synonym reversals while the pure geometric ZeroNN substrate succeeds!
    """

    def __init__(self, vocab_size: int = VOCAB_SIZE, *, smoothing: float = 0.25) -> None:
        self.vocab_size = int(vocab_size)
        self.smoothing = float(smoothing)
        self.bi_cnt: dict[int, dict[int, int]] = {}
        self.tri_cnt: dict[tuple[int, int], dict[int, int]] = {}
        self.seen_vocab: set[int] = set()
        self._prev2: Optional[int] = None
        self._prev1: Optional[int] = None

    def reset_episode_boundary(self) -> None:
        self._prev2 = None
        self._prev1 = None

    def observe(self, token_id: int) -> None:
        t = int(token_id)
        self.seen_vocab.add(t)
        if self._prev1 is not None:
            row_b = self.bi_cnt.setdefault(self._prev1, {})
            row_b[t] = row_b.get(t, 0) + 1
            if self._prev2 is not None:
                row_t = self.tri_cnt.setdefault((self._prev2, self._prev1), {})
                row_t[t] = row_t.get(t, 0) + 1
        self._prev2 = self._prev1
        self._prev1 = t

    def exact_bigram_count(self, prev_tok: int, next_tok: int) -> int:
        return int(self.bi_cnt.get(int(prev_tok), {}).get(int(next_tok), 0))

    def exact_trigram_count(self, prev2_tok: int, prev1_tok: int, next_tok: int) -> int:
        return int(self.tri_cnt.get((int(prev2_tok), int(prev1_tok)), {}).get(int(next_tok), 0))

    def predict(self, prev_tok: int, *, prev2_tok: Optional[int] = None) -> dict[str, float]:
        # Backoff: exact trigram if observed, else exact bigram, else uniform over seen vocab
        row: dict[int, int] = {}
        if prev2_tok is not None and (int(prev2_tok), int(prev_tok)) in self.tri_cnt:
            row = self.tri_cnt[(int(prev2_tok), int(prev_tok))]
        elif int(prev_tok) in self.bi_cnt:
            row = self.bi_cnt[int(prev_tok)]
        sm = self.smoothing
        tot = float(sum(row.values())) + sm * float(self.vocab_size)
        return {str(w): (float(row.get(w, 0)) + sm) / tot for w in range(self.vocab_size)}


# ---------------------------------------------------------------------------
# BS-USRC World Generator & Single-World Evaluation (`workers=1`)
# ---------------------------------------------------------------------------


def build_bs_usrc_world(seed: int) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    """
    Construct one deterministic `BS-USRC` world (`R = 6` roles x `m = 4` synonyms = `24` opaque tokens):
      - Phase 1 (`bridge_eps`): Forward cycle `r -> (r+1) % R` mixing synonyms across shared contexts so
        2-hop `(L_sem, R_sem)` resonance clusters all 4 synonyms per role on `S^{D-1}`.
      - Phase 2 (`rev_eps`): Causal reversal `r -> (r-1) % R` seen EXCLUSIVELY on synonym subtype `0`!
        Every reversed probe on unseen subtypes `2 & 3` (`w_{r,2} -> w_{r-1,*}`, `w_{r,3} -> w_{r-1,*}`)
        has STRICTLY ZERO exact bigram and trigram counts in the entire training stream!
    """
    rng = np.random.default_rng(int(seed))
    bridge_eps: list[tuple[int, ...]] = []
    for _ in range(18):
        sr = int(rng.integers(0, N_ROLES))
        ep = tuple(
            _tok_id((sr + step) % N_ROLES, int(rng.integers(0, N_SYNONYMS)) if (step % 2 == 1) else int(rng.integers(0, 2)))
            for step in range(N_ROLES + 1)
        )
        bridge_eps.append(ep)
    for sub in range(N_SYNONYMS):
        for sr in range(N_ROLES):
            ep = tuple(_tok_id((sr + k) % N_ROLES, sub if k == 1 else (k % 2)) for k in range(4))
            bridge_eps.append(ep)

    rev_eps: list[tuple[int, ...]] = []
    for _ in range(8):
        sr = int(rng.integers(0, N_ROLES))
        ep = tuple(_tok_id((sr - k) % N_ROLES, 0) for k in range(N_ROLES + 1))
        rev_eps.append(ep)
    return bridge_eps, rev_eps


def _eval_direction(
    sub: PureGeometricZeroNNSubstrate,
    *,
    direction: int,
    subtypes: Sequence[int] = (2, 3),
) -> dict[str, float]:
    nlls: list[float] = []
    role_hits: list[float] = []
    p_roles: list[float] = []
    for r in range(N_ROLES):
        tgt_r = (r + direction) % N_ROLES
        for st in subtypes:
            rd = sub.predict_pre_reveal(_tok_id(r, st))
            p_role = sum(rd.probs_by_token[str(_tok_id(tgt_r, s))] for s in range(N_SYNONYMS))
            nlls.append(-math.log(max(p_role / float(N_SYNONYMS), 1e-12)))
            role_hits.append(1.0 if (rd.top_token is not None and _role_of(rd.top_token) == tgt_r) else 0.0)
            p_roles.append(p_role)
    return {
        "nll": float(np.mean(nlls)),
        "role_acc": float(np.mean(role_hits)),
        "p_role": float(np.mean(p_roles)),
    }


def _eval_count_cache_direction(
    cache: ExternalExactNgramCountCache,
    *,
    direction: int,
    subtypes: Sequence[int] = (2, 3),
) -> dict[str, float]:
    nlls: list[float] = []
    role_hits: list[float] = []
    p_roles: list[float] = []
    max_bi_cnt = 0
    max_tri_cnt = 0
    for r in range(N_ROLES):
        tgt_r = (r + direction) % N_ROLES
        prev2_r = (r - direction) % N_ROLES
        for st in subtypes:
            u = _tok_id(r, st)
            probs = cache.predict(u, prev2_tok=_tok_id(prev2_r, st))
            p_role = sum(probs[str(_tok_id(tgt_r, s))] for s in range(N_SYNONYMS))
            nlls.append(-math.log(max(p_role / float(N_SYNONYMS), 1e-12)))
            top_tok = min(probs.keys(), key=lambda k: (-probs[k], int(k)))
            role_hits.append(1.0 if _role_of(top_tok) == tgt_r else 0.0)
            p_roles.append(p_role)
            for s in range(N_SYNONYMS):
                max_bi_cnt = max(max_bi_cnt, cache.exact_bigram_count(u, _tok_id(tgt_r, s)))
                max_tri_cnt = max(max_tri_cnt, cache.exact_trigram_count(_tok_id(prev2_r, st), u, _tok_id(tgt_r, s)))
    return {
        "nll": float(np.mean(nlls)),
        "role_acc": float(np.mean(role_hits)),
        "p_role": float(np.mean(p_roles)),
        "max_exact_bigram_count": int(max_bi_cnt),
        "max_exact_trigram_count": int(max_tri_cnt),
    }


def run_single_world(world_idx: int) -> dict[str, Any]:
    seed = 93001 + int(world_idx) * 17
    salt = 94001 + int(world_idx) * 19
    bridge_eps, rev_eps = build_bs_usrc_world(seed)

    cfg_geo = PureGeometricConfig()
    cfg_1w = PureGeometricConfig(alpha_s2f=0.0)
    cfg_ug = PureGeometricConfig(use_surprise_gate_on_s2f=False)
    cfg_frz = PureGeometricConfig(frozen_body=True)

    sub_geo = PureGeometricZeroNNSubstrate(config=cfg_geo, seed=seed, opaque_salt_seed=salt)
    sub_ref = PureGeometricZeroNNSubstrate(config=cfg_geo, seed=seed, opaque_salt_seed=salt)
    sub_1w = PureGeometricZeroNNSubstrate(config=cfg_1w, seed=seed, opaque_salt_seed=salt)
    sub_ug = PureGeometricZeroNNSubstrate(config=cfg_ug, seed=seed, opaque_salt_seed=salt)
    sub_frz = PureGeometricZeroNNSubstrate(config=cfg_frz, seed=seed, opaque_salt_seed=salt)
    cache = ExternalExactNgramCountCache(vocab_size=VOCAB_SIZE, smoothing=0.25)

    _require(sub_geo.vocab_size == 0, "Pure geometric substrate did not start empty (V=0)!")
    Q_ref = _make_haar_reflection(cfg_geo.dim, seed + 500)

    # Track real non-tie streaming decisions and isolated 0-bit channel cuts on `sub_geo`
    cut_flips: dict[str, int] = {c: 0 for c in CHANNEL_CUTS}
    cut_l1_sums: dict[str, float] = {c: 0.0 for c in CHANNEL_CUTS}
    n_non_tie_decisions = 0
    cuts_all_0bit_restored = True

    def _stream_episodes(episodes: Sequence[tuple[int, ...]], *, reflect_at_ep: Optional[int] = None) -> None:
        nonlocal n_non_tie_decisions, cuts_all_0bit_restored
        for ep_i, ep in enumerate(episodes):
            if reflect_at_ep is not None and ep_i == reflect_at_ep:
                # Apply mid-stream det(Q) = -1 reflection BETWEEN token births/episodes on `sub_ref`!
                sub_ref.apply_orthogonal_frame(Q_ref)
            for s in (sub_geo, sub_ref, sub_1w, sub_ug, sub_frz):
                s.reset_episode_boundary()
            cache.reset_episode_boundary()
            for step_i, t in enumerate(ep):
                if step_i > 0 and sub_geo.vocab_size >= 4:
                    dig_pre = sub_geo.state_digest()
                    base = sub_geo.predict_pre_reveal()
                    p_sorted = sorted(base.probs_by_token.values(), reverse=True)
                    if len(p_sorted) >= 2 and (p_sorted[0] - p_sorted[1]) > 1e-9:
                        n_non_tie_decisions += 1
                        for c_name in CHANNEL_CUTS:
                            cr = sub_geo.predict_pre_reveal(**{c_name: True})
                            if sub_geo.state_digest() != dig_pre:
                                cuts_all_0bit_restored = False
                            if cr.top_token != base.top_token:
                                cut_flips[c_name] += 1
                            l1 = sum(abs(base.probs_by_token[k] - cr.probs_by_token[k]) for k in base.probs_by_token)
                            cut_l1_sums[c_name] += l1
                for s in (sub_geo, sub_ref, sub_1w, sub_ug, sub_frz):
                    s.observe_blank_slate_token(t)
                cache.observe(t)

    # Phase 1: Bridge Exposure (mid-stream det(Q)=-1 reflection at ep 8!)
    _stream_episodes(bridge_eps, reflect_at_ep=8)

    # Save forward snapshot for live state transplant test (Gate A) & pre-reversal clone probe!
    fwd_donor = sub_geo.clone()
    # Disposable-clone Betti-Onsager forward handedness across all 6 consecutive triples (r, r+1, r+2)
    dig_probe_pre = sub_geo.state_digest()
    bo_fwd = float(
        np.mean(
            [
                sub_geo.probe_order_handedness_clone(_tok_id(r, 2), _tok_id((r + 2) % N_ROLES, 2), _tok_id((r + 1) % N_ROLES, 2))
                for r in range(N_ROLES)
            ]
        )
    )
    clone_probe_0bit_ok = sub_geo.state_digest() == dig_probe_pre

    # Evaluate pre-silence forward transfer, then run 50 quiet silence ticks!
    pre_sil_2w = _eval_direction(sub_geo, direction=+1, subtypes=(2, 3))
    pre_sil_1w = _eval_direction(sub_1w, direction=+1, subtypes=(2, 3))
    for s in (sub_geo, sub_ref, sub_1w, sub_ug):
        s.step_quiet_silence(SILENCE_TICKS)
    post_sil_2w = _eval_direction(sub_geo, direction=+1, subtypes=(2, 3))
    post_sil_1w = _eval_direction(sub_1w, direction=+1, subtypes=(2, 3))

    ret_2w = float(post_sil_2w["p_role"] / max(pre_sil_2w["p_role"], 1e-12))
    ret_1w = float(post_sil_1w["p_role"] / max(pre_sil_1w["p_role"], 1e-12))

    # Phase 2: Causal Reversal (EXCLUSIVELY subtype 0!)
    _stream_episodes(rev_eps)

    # Post-reversal disposable-clone Betti-Onsager probe on the SAME triples (r, r+1, r+2) — MUST flip negative!
    dig_probe_post = sub_geo.state_digest()
    bo_rev = float(
        np.mean(
            [
                sub_geo.probe_order_handedness_clone(_tok_id(r, 2), _tok_id((r + 2) % N_ROLES, 2), _tok_id((r + 1) % N_ROLES, 2))
                for r in range(N_ROLES)
            ]
        )
    )
    clone_probe_0bit_ok = clone_probe_0bit_ok and (sub_geo.state_digest() == dig_probe_post)

    # Evaluate strictly 0-count unseen subtypes 2 & 3 on REVERSED direction!
    geo_rev = _eval_direction(sub_geo, direction=-1, subtypes=(2, 3))
    ref_rev = _eval_direction(sub_ref, direction=-1, subtypes=(2, 3))
    ug_rev = _eval_direction(sub_ug, direction=-1, subtypes=(2, 3))
    frz_rev = _eval_direction(sub_frz, direction=-1, subtypes=(2, 3))
    cnt_rev = _eval_count_cache_direction(cache, direction=-1, subtypes=(2, 3))
    _require(
        cnt_rev["max_exact_bigram_count"] == 0 and cnt_rev["max_exact_trigram_count"] == 0,
        f"World {world_idx}: leaked non-zero exact count into unseen reversal probes!",
    )

    # Mid-stream det(Q)=-1 reflection invariance error across all 24 tokens & birth Gram equality
    max_ref_prob_err = 0.0
    for w in range(VOCAB_SIZE):
        p1 = sub_geo.predict_pre_reveal(w).probs_by_token
        p2 = sub_ref.predict_pre_reveal(w).probs_by_token
        max_ref_prob_err = max(max_ref_prob_err, max(abs(p1[k] - p2[k]) for k in p1))
    ref_nll_err = abs(geo_rev["nll"] - ref_rev["nll"])
    birth_gram_eq = (
        sub_geo.same_birth_receipt()["birth_gram_sha256"]
        == sub_ref.same_birth_receipt()["birth_gram_sha256"]
    )

    # ReafferentCut 0-bit self-echo clamp verification on live post-reversal organism
    dig_pre_echo = sub_geo.state_digest()
    echo_out = sub_geo.observe_blank_slate_token(9999, is_self_emitted=True)
    # Note: self_echo_clamped counter increments on echo; verify all continuous physics arrays stayed 0-bit identical!
    snap_pre = sub_geo.snapshot()
    sub_geo.observe_blank_slate_token(9998, is_self_emitted=True)
    snap_post = sub_geo.snapshot()
    reafferent_arrays_0bit = all(
        np.array_equal(snap_pre[k], snap_post[k])
        for k in ("Z", "Z_anchor", "L_sem", "R_sem", "R_fast", "R_slow", "K_fast", "K_slow", "A_fast", "A_slow", "M_fast", "M_slow", "U_fast", "U_slow", "P_burg", "psi", "x_strike")
    )
    _require(bool(echo_out["reafferent_clamped"]) and reafferent_arrays_0bit, "ReafferentCut array invariance failed!")
    _ = dig_pre_echo

    # Gate A Live State Transplant: transplant forward donor into a reversed copy -> non-tie
    # predictions MUST move from reversed role (r-1) back to donor's forward role (r+1) with 0-bit donor preservation!
    recipient = sub_geo.clone()
    donor_dig_before = fwd_donor.state_digest()
    pre_diff_count = 0
    moved_hits = 0
    matched_donor = 0
    for r in range(N_ROLES):
        for st in (2, 3):
            u = _tok_id(r, st)
            before_top = recipient.predict_pre_reveal(u).top_token
            donor_top = fwd_donor.predict_pre_reveal(u).top_token
            if before_top != donor_top:
                pre_diff_count += 1
    _require(pre_diff_count >= int(N_ROLES * 2 * 0.80), f"Too few pre-transplant differences: {pre_diff_count}/12")
    recipient.transplant_living_state_from(fwd_donor)
    donor_0bit_ok = fwd_donor.state_digest() == donor_dig_before
    for r in range(N_ROLES):
        for st in (2, 3):
            u = _tok_id(r, st)
            after_top = recipient.predict_pre_reveal(u).top_token
            donor_top = fwd_donor.predict_pre_reveal(u).top_token
            if after_top == donor_top:
                matched_donor += 1
            if after_top is not None and _role_of(after_top) == (r + 1) % N_ROLES:
                moved_hits += 1

    # Gate A automated AST + live runtime state purity audit on this world's live organism
    purity = audit_pure_geometric_substrate_purity(sub_geo)

    return {
        "world_idx": int(world_idx),
        "seed": int(seed),
        "purity_gate_a_passed": bool(purity["purity_gate_a_passed"]),
        "max_k_conservation_err": float(sub_geo.max_k_conservation_err),
        "midstream_det_minus1_max_prob_err": float(max_ref_prob_err),
        "midstream_det_minus1_nll_err": float(ref_nll_err),
        "birth_gram_det_minus1_exact": bool(birth_gram_eq),
        "reafferent_arrays_0bit": bool(reafferent_arrays_0bit),
        "clone_probe_0bit_ok": bool(clone_probe_0bit_ok),
        "transplant_donor_0bit_ok": bool(donor_0bit_ok),
        "transplant_matched_donor_frac": float(matched_donor) / float(N_ROLES * 2),
        "transplant_moved_to_fwd_role_frac": float(moved_hits) / float(N_ROLES * 2),
        "silence_50tick_retention_two_way": ret_2w,
        "silence_50tick_retention_one_way": ret_1w,
        "geo_unseen_rev_nll": float(geo_rev["nll"]),
        "geo_unseen_rev_role_acc": float(geo_rev["role_acc"]),
        "geo_unseen_rev_p_role": float(geo_rev["p_role"]),
        "frozen_unseen_rev_nll": float(frz_rev["nll"]),
        "frozen_unseen_rev_role_acc": float(frz_rev["role_acc"]),
        "count_cache_unseen_rev_nll": float(cnt_rev["nll"]),
        "count_cache_unseen_rev_role_acc": float(cnt_rev["role_acc"]),
        "count_cache_max_exact_bigram": int(cnt_rev["max_exact_bigram_count"]),
        "count_cache_max_exact_trigram": int(cnt_rev["max_exact_trigram_count"]),
        "ungated_unseen_rev_nll": float(ug_rev["nll"]),
        "ungated_unseen_rev_role_acc": float(ug_rev["role_acc"]),
        "betti_onsager_fwd_score": float(bo_fwd),
        "betti_onsager_rev_score": float(bo_rev),
        "n_non_tie_streaming_decisions": int(n_non_tie_decisions),
        "cuts_all_0bit_restored": bool(cuts_all_0bit_restored),
        "channel_cut_flips": dict(cut_flips),
        "channel_cut_mean_l1": {c: float(cut_l1_sums[c] / max(n_non_tie_decisions, 1)) for c in CHANNEL_CUTS},
    }


def summarize_from_world_rows(world_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Recompute ALL primary summaries, Holm-Bonferroni p-values, and Gate A/B/C verdicts directly from raw per-world rows."""
    n = len(world_rows)
    _require(n == N_WORLDS, f"Expected {N_WORLDS} worlds, got {n}")

    # Primary paired contrast vectors (positive => Pure Geometric ZeroNN wins!)
    contrasts: dict[str, list[float]] = {
        "H1_geo_beats_frozen_unseen_rev_nll": [r["frozen_unseen_rev_nll"] - r["geo_unseen_rev_nll"] for r in world_rows],
        "H2_geo_beats_count_cache_unseen_rev_nll": [r["count_cache_unseen_rev_nll"] - r["geo_unseen_rev_nll"] for r in world_rows],
        "H3_geo_beats_ungated_reversal_nll": [r["ungated_unseen_rev_nll"] - r["geo_unseen_rev_nll"] for r in world_rows],
        "H4_two_way_beats_one_way_50tick_silence": [
            r["silence_50tick_retention_two_way"] - r["silence_50tick_retention_one_way"] for r in world_rows
        ],
        "H5_geo_beats_count_cache_unseen_rev_role_acc": [
            r["geo_unseen_rev_role_acc"] - r["count_cache_unseen_rev_role_acc"] for r in world_rows
        ],
        "H6_clone_betti_onsager_reversal_flip": [r["betti_onsager_fwd_score"] - r["betti_onsager_rev_score"] for r in world_rows],
    }

    alpha_bonf = FAMILYWISE_ALPHA / float(N_PRIMARY_TESTS)
    z_star = _norm_ppf(1.0 - alpha_bonf)
    t_star = _student_t_ppf_upper(alpha_bonf, df=n - 1)

    raw_p: dict[str, float] = {}
    test_stats: dict[str, dict[str, Any]] = {}
    for name, diffs in contrasts.items():
        arr = np.asarray(diffs, dtype=np.float64)
        mean_d = float(np.mean(arr))
        sd_d = float(np.std(arr, ddof=1))
        se_d = sd_d / math.sqrt(float(n))
        cohen_d = mean_d / max(sd_d, 1e-12)
        t_stat = mean_d / max(se_d, 1e-12)
        sim_lb_t = mean_d - t_star * se_d
        sim_lb_z = mean_d - z_star * se_d
        p_ex = exact_exhaustive_signflip_pvalue(diffs)
        raw_p[name] = p_ex
        test_stats[name] = {
            "mean_diff": mean_d,
            "sd_diff": sd_d,
            "se_diff": se_d,
            "cohen_d": cohen_d,
            "t_stat": t_stat,
            "noncentrality_sqrtN_d": math.sqrt(float(n)) * cohen_d,
            "simultaneous_lower_bound_t": sim_lb_t,
            "simultaneous_lower_bound_z": sim_lb_z,
            "p_exact_signflip": p_ex,
            "worlds_positive": int(np.sum(arr > 0.0)),
            "n_worlds": n,
        }

    p_holm = holm_bonferroni(raw_p)
    for name in test_stats:
        test_stats[name]["p_holm"] = float(p_holm[name])
        test_stats[name]["passed_holm_0_01"] = bool(
            p_holm[name] < FAMILYWISE_ALPHA and test_stats[name]["simultaneous_lower_bound_t"] > 0.0
        )

    # Aggregate 5-channel cut rates across all streaming non-tie decisions
    tot_non_tie = sum(int(r["n_non_tie_streaming_decisions"]) for r in world_rows)
    agg_cuts: dict[str, dict[str, float]] = {}
    for c_name in CHANNEL_CUTS:
        fl = sum(int(r["channel_cut_flips"][c_name]) for r in world_rows)
        agg_cuts[c_name] = {
            "flips": int(fl),
            "total_non_tie": int(tot_non_tie),
            "flip_rate": float(fl) / float(max(tot_non_tie, 1)),
            "mean_l1": float(np.mean([r["channel_cut_mean_l1"][c_name] for r in world_rows])),
        }

    # Gate A / B / C exact verdicts
    gate_a_pass = (
        all(bool(r["purity_gate_a_passed"]) for r in world_rows)
        and all(bool(r["transplant_donor_0bit_ok"]) for r in world_rows)
        and all(r["transplant_matched_donor_frac"] == 1.0 for r in world_rows)
        and all(r["transplant_moved_to_fwd_role_frac"] == 1.0 for r in world_rows)
    )
    gate_b_pass = (
        all(ts["passed_holm_0_01"] for ts in test_stats.values())
        and test_stats["H1_geo_beats_frozen_unseen_rev_nll"]["mean_diff"] >= 0.80
        and test_stats["H2_geo_beats_count_cache_unseen_rev_nll"]["mean_diff"] >= 0.80
        and float(np.mean([r["silence_50tick_retention_two_way"] for r in world_rows])) >= 0.70
        and all(r["count_cache_max_exact_bigram"] == 0 and r["count_cache_max_exact_trigram"] == 0 for r in world_rows)
        and max(r["midstream_det_minus1_max_prob_err"] for r in world_rows) <= 1e-11
        and max(r["max_k_conservation_err"] for r in world_rows) <= 1e-12
        and all(bool(r["birth_gram_det_minus1_exact"]) and bool(r["reafferent_arrays_0bit"]) and bool(r["clone_probe_0bit_ok"]) and bool(r["cuts_all_0bit_restored"]) for r in world_rows)
        and all(agg_cuts[c]["flip_rate"] >= 0.05 for c in CHANNEL_CUTS)
    )

    # Gate C: Exact Analytical Ceiling & Paired Power Summary
    nll_uniform = math.log(float(VOCAB_SIZE))
    nll_role_ceiling = math.log(float(N_SYNONYMS))
    analytical_headroom = nll_uniform - nll_role_ceiling  # ln(6) = 1.79176 nats
    gate_c = {
        "vocab_size": VOCAB_SIZE,
        "n_roles": N_ROLES,
        "n_synonyms_per_role": N_SYNONYMS,
        "n_worlds": n,
        "n_primary_tests": N_PRIMARY_TESTS,
        "familywise_alpha": FAMILYWISE_ALPHA,
        "bonferroni_alpha": alpha_bonf,
        "critical_z_star": z_star,
        "critical_t_star_df15": t_star,
        "analytical_ceiling_frozen_nll": nll_uniform,
        "analytical_ceiling_count_cache_nll_lower_bound": nll_uniform,
        "analytical_ceiling_pure_geo_role_nll": nll_role_ceiling,
        "analytical_headroom_nats": analytical_headroom,
        "analytical_probability_lift_factor": float(N_ROLES),
        "expected_min_simultaneous_lower_bound_all_6_tests": min(
            ts["simultaneous_lower_bound_t"] for ts in test_stats.values()
        ),
        "all_6_simultaneous_lower_bounds_positive": all(
            ts["simultaneous_lower_bound_t"] > 0.0 for ts in test_stats.values()
        ),
        "gate_c_passed": bool(
            analytical_headroom > 1.5
            and all(ts["simultaneous_lower_bound_t"] > 0.0 for ts in test_stats.values())
        ),
    }

    return {
        "n_worlds": n,
        "means": {
            "geo_unseen_rev_nll": float(np.mean([r["geo_unseen_rev_nll"] for r in world_rows])),
            "geo_unseen_rev_role_acc": float(np.mean([r["geo_unseen_rev_role_acc"] for r in world_rows])),
            "geo_unseen_rev_p_role": float(np.mean([r["geo_unseen_rev_p_role"] for r in world_rows])),
            "frozen_unseen_rev_nll": float(np.mean([r["frozen_unseen_rev_nll"] for r in world_rows])),
            "frozen_unseen_rev_role_acc": float(np.mean([r["frozen_unseen_rev_role_acc"] for r in world_rows])),
            "count_cache_unseen_rev_nll": float(np.mean([r["count_cache_unseen_rev_nll"] for r in world_rows])),
            "count_cache_unseen_rev_role_acc": float(np.mean([r["count_cache_unseen_rev_role_acc"] for r in world_rows])),
            "ungated_unseen_rev_nll": float(np.mean([r["ungated_unseen_rev_nll"] for r in world_rows])),
            "ungated_unseen_rev_role_acc": float(np.mean([r["ungated_unseen_rev_role_acc"] for r in world_rows])),
            "silence_50tick_retention_two_way": float(np.mean([r["silence_50tick_retention_two_way"] for r in world_rows])),
            "silence_50tick_retention_one_way": float(np.mean([r["silence_50tick_retention_one_way"] for r in world_rows])),
            "betti_onsager_fwd_score": float(np.mean([r["betti_onsager_fwd_score"] for r in world_rows])),
            "betti_onsager_rev_score": float(np.mean([r["betti_onsager_rev_score"] for r in world_rows])),
        },
        "worst_case_invariants": {
            "max_k_conservation_err": float(max(r["max_k_conservation_err"] for r in world_rows)),
            "max_midstream_det_minus1_prob_err": float(max(r["midstream_det_minus1_max_prob_err"] for r in world_rows)),
            "max_midstream_det_minus1_nll_err": float(max(r["midstream_det_minus1_nll_err"] for r in world_rows)),
            "max_exact_bigram_on_unseen_probes": int(max(r["count_cache_max_exact_bigram"] for r in world_rows)),
            "max_exact_trigram_on_unseen_probes": int(max(r["count_cache_max_exact_trigram"] for r in world_rows)),
            "all_worlds_purity_passed": all(bool(r["purity_gate_a_passed"]) for r in world_rows),
            "all_worlds_transplant_100pct": all(
                r["transplant_matched_donor_frac"] == 1.0 and r["transplant_moved_to_fwd_role_frac"] == 1.0
                for r in world_rows
            ),
            "all_worlds_reafferent_0bit": all(bool(r["reafferent_arrays_0bit"]) for r in world_rows),
            "all_worlds_clone_probe_0bit": all(bool(r["clone_probe_0bit_ok"]) for r in world_rows),
            "all_worlds_cuts_0bit_restored": all(bool(r["cuts_all_0bit_restored"]) for r in world_rows),
        },
        "primary_tests_holm": test_stats,
        "channel_cuts_aggregate": agg_cuts,
        "gate_c_analytical_ceiling_and_power": gate_c,
        "verdict": {
            "gate_a_passed": bool(gate_a_pass),
            "gate_b_passed": bool(gate_b_pass),
            "gate_c_passed": bool(gate_c["gate_c_passed"]),
            "all_gates_passed": bool(gate_a_pass and gate_b_pass and gate_c["gate_c_passed"]),
        },
    }


def verify_receipt_file(receipt_path: Path) -> None:
    _require(receipt_path.is_file(), f"Receipt not found: {receipt_path.name}")
    raw = receipt_path.read_text(encoding="utf-8")
    verify_zero_path_leaks(raw)

    sidecar = Path(str(receipt_path) + ".sha256")
    _require(sidecar.is_file(), f"Missing .sha256 sidecar for {receipt_path.name}")
    exp_sha = sidecar.read_text(encoding="utf-8").strip().split()[0]
    act_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    _require(act_sha == exp_sha, f"Receipt SHA-256 mismatch: {act_sha} != {exp_sha}")

    rec = json.loads(raw)
    _check_all_finite(rec)
    _require(rec.get("schema_version") == "cartan.phase9.bs_usrc.falsifier_receipt.v1", "Schema mismatch")
    _require(int(rec.get("workers", 0)) == 1, "Receipt must be workers=1")

    # Exact summary & Holm p-value recomputation directly from raw per-world rows!
    recomp = summarize_from_world_rows(rec["world_rows"])
    _require(recomp == rec["summary"], "Recomputed summary from raw per-world rows does not match stored summary!")
    _require(bool(recomp["verdict"]["all_gates_passed"]), f"BS-USRC verdict failed: {recomp['verdict']}")

    # Live bundle SHA-256 check
    live_manifest, live_bundle_sha = compute_bundle_manifest()
    _require(
        rec["provenance"]["bundle_sha256"] == live_bundle_sha
        and rec["provenance"]["bundle_file_sha256"] == live_manifest,
        "Source bundle SHA-256 mismatch against live disk files",
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 9 Pure Geometric ZeroNN BS-USRC Open-Bench Falsifier (workers=1)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", action="store_true", help="Run full 16-world BS-USRC open-bench verification (workers=1)")
    group.add_argument("--verify-receipt", type=str, help="Verify saved BS-USRC receipt JSON + .sha256 sidecar")
    parser.add_argument("--output", type=str, default=str(DEFAULT_RECEIPT_PATH), help="Output receipt JSON path")
    args = parser.parse_args(argv)

    if args.verify_receipt:
        rp = Path(args.verify_receipt)
        if not rp.is_absolute():
            rp = (_REPO_ROOT / rp).resolve()
        verify_receipt_file(rp)
        print(f"PHASE9_BS_USRC_RECEIPT_VERIFIED_OK: {rp.name}")
        return 0

    git_info = get_git_info()
    bundle_manifest, bundle_sha = compute_bundle_manifest()
    world_rows = [run_single_world(i) for i in range(N_WORLDS)]
    summary = summarize_from_world_rows(world_rows)

    rec = {
        "schema_version": "cartan.phase9.bs_usrc.falsifier_receipt.v1",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "regime": "BS-USRC (Blank-Slate Unseen-Synonym Reversing Chain, R=6 x m=4 = 24, mid-stream det(Q)=-1, 50-tick silence)",
        "workers": 1,
        "rust_u7_fp_kernel_spec": RUST_U7_FP_KERNEL_SPEC,
        "summary": summary,
        "world_rows": world_rows,
        "provenance": {
            "git_branch": git_info["git_branch"],
            "git_head_at_run": git_info["git_head"],
            "git_clean_at_run": bool(git_info["git_clean"]),
            "python_optimize": int(sys.flags.optimize),
            "bundle_sha256": bundle_sha,
            "bundle_file_sha256": bundle_manifest,
        },
    }
    _check_all_finite(rec)
    payload = json.dumps(rec, indent=2, sort_keys=True) + "\n"
    verify_zero_path_leaks(payload)

    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = (_REPO_ROOT / out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    sidecar = Path(str(out_path) + ".sha256")
    sidecar.write_text(f"{digest}  {out_path.name}\n", encoding="utf-8")

    verify_receipt_file(out_path)

    m = summary["means"]
    v = summary["verdict"]
    print(f"PHASE9_BS_USRC_VERDICT: ALL_GATES_PASSED={v['all_gates_passed']} (A={v['gate_a_passed']}, B={v['gate_b_passed']}, C={v['gate_c_passed']})")
    print(
        f"UNSEEN_REV_NLL: geo={m['geo_unseen_rev_nll']:.4f} (acc={m['geo_unseen_rev_role_acc']:.3f}) | "
        f"frozen={m['frozen_unseen_rev_nll']:.4f} (acc={m['frozen_unseen_rev_role_acc']:.3f}) | "
        f"count_cache={m['count_cache_unseen_rev_nll']:.4f} (acc={m['count_cache_unseen_rev_role_acc']:.3f}) | "
        f"ungated={m['ungated_unseen_rev_nll']:.4f} (acc={m['ungated_unseen_rev_role_acc']:.3f})"
    )
    print(
        f"SILENCE_50TICK: two_way={m['silence_50tick_retention_two_way']:.3f} vs "
        f"one_way={m['silence_50tick_retention_one_way']:.3f}"
    )
    print(f"BETTI_ONSAGER_CLONE: fwd={m['betti_onsager_fwd_score']:+.4e} -> rev={m['betti_onsager_rev_score']:+.4e}")
    print(f"CHANNEL_CUTS: {json.dumps({k: round(val['flip_rate'], 4) for k, val in summary['channel_cuts_aggregate'].items()}, sort_keys=True)}")
    print(f"INVARIANTS: {json.dumps(summary['worst_case_invariants'], sort_keys=True)}")
    print(f"RECEIPT_SHA256: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
