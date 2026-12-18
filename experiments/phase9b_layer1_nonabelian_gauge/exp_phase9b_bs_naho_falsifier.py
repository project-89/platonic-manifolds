#!/usr/bin/env python3
"""
Phase 9B Layer 1 Open-Bench Falsification Driver — Blank-Slate Non-Abelian Holonomy & Order (`BS-NAHO`)
(`experiments/phase9b_layer1_nonabelian_gauge/exp_phase9b_bs_naho_falsifier.py`).

Tests Layer 1 Living Non-Abelian Matter (+) Gauge ZeroNN (`zero_nn.living_nonabelian_gauge_substrate`,
ZERO pair-count tables, ZERO n-gram lookup dicts, ZERO backpropagation, ZERO hardcoded token roles,
`V = 0` blank-slate birth) across `N = 16` disjoint worlds (`seeds 992000..992015`, `workers = 1`,
exact exhaustive `2^16 = 65,536` paired sign-flip permutation tests + Holm-Bonferroni at `alpha = 0.01`):

  - **Gate A (Purity & Live State Transplant):**
      1. Automated AST + live-instance purity gate (`audit_living_nonabelian_gauge_purity`): `0` bare
         asserts, `0` forbidden imports, `0` count-table identifiers, `0` unexpected dicts, `10` Rust
         `U7`+Layer-1 primitives.
      2. Live state transplant moves `100%` of non-tie 2-step predictions with the donor's living
         Matter (+) Gauge state (`0`-bit donor preservation).
  - **Gate B (Non-Abelian Multi-Word Order Holonomy, Gauge-CLR Transfer, Silence, Reversal & Invariants):**
      - Strictly `0`-count 2-step non-Abelian test clauses `[s, g_a, g_b, br] -> G_b(G_a(s))` vs swapped
        `[s, g_b, g_a, br] -> G_a(G_b(s))` (`max_exact_bigram(g_a, g_b) == 0`, `max_exact_bigram(g_b, br) == 0`,
        `max_exact_trigram == 0`, `max_exact_4gram == 0`, `max_exact_rare_s3_bigram == 0`!).
      - `8/8` primary Holm-Bonferroni hypotheses (`alpha = 0.01`):
          * `H1`: Zero-shot 2-step Non-Abelian beats `frozen_body` (`dK=dA=dH=dU=0`)
          * `H2`: Zero-shot 2-step Non-Abelian beats external exact `bi_cnt/tri_cnt/quad_cnt` count cache
          * `H3`: Zero-shot 2-step Non-Abelian beats `single_global_u_only` (Phase 9 single-transport control)
          * `H4`: Zero-shot 2-step Non-Abelian beats living `commuting_abelian_mode` (`[U_a, U_b] = 0`)
          * `H5`: Rare-synonym `S_3` zero-shot transfer beats no-Gauge-CLR ablation (`eta_k_gauge=0, pool=0`)
          * `H6`: `50`-tick quiet silence retention: Two-Way beats One-Way (`alpha_s2f = alpha_gauge_s2f = 0`)
          * `H7`: Mid-stream non-Abelian algebra reversal (`G0 -> G0^-1, G1 <-> G2`): Surprise-Gated beats Ungated
          * `H8`: Disposable-clone holonomy commutator probe (`0`-bit parent) beats Commuting Abelian (`0.0`)
      - Universal invariants (`16/16` worlds): conserved zero-sum Matter & Gauge `CliffordCLR`
        (`|sum Delta K| <= 1e-12`), unsupervised Matter (`gamma <= 0.15`) vs Gauge/Bridge (`gamma >= 0.85`)
        separation, mid-stream Haar `det(Q) = -1` reflection covariance (`<= 1e-11`), `0`-bit `ReafferentCut`
        & clone probe, exact `A <-> B` antisymmetry (`<= 1e-13`), and causal `cut_holo_gauge` decision shift!
  - **Gate C (Exact Analytical Ceilings & Paired Power):**
      - Frozen ceiling `ln(39) = 3.6636 nats`, exact n-gram count cache state-uniform ceiling `ln(12) = 2.4849 nats`,
        pure-geometric target-role ceiling `ln(3) = 1.0986 nats`, headroom `ln(4) = 1.3863 nats` (`4.0x` lift),
        Bonferroni `alpha / 8 = 0.00125`, `z*`, `t*_{15}`, Cohen's `d`, and simultaneous lower bounds!

Runtime Purity:
  - Python stdlib + NumPy ONLY (ZERO `scipy`, ZERO ML/DL, ZERO `pickle`, ZERO bare `assert`).
  - Strictly `workers = 1`, bit-exact across `python3` and `python3 -O`, zero workstation path leaks.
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

from experiments.phase9_pure_geometric_bs_usrc.exp_phase9_bs_usrc_falsifier import (
    _norm_ppf,
    _student_t_ppf_upper,
    exact_exhaustive_signflip_pvalue,
    holm_bonferroni,
)
from zero_nn.living_nonabelian_gauge_substrate import (
    RUST_U7_LAYER1_GAUGE_SPEC,
    LivingNonAbelianGaugeConfig,
    LivingNonAbelianGaugeSubstrate,
    audit_living_nonabelian_gauge_purity,
)
from zero_nn.path_hygiene import verify_zero_path_leaks

DEFAULT_RECEIPT_PATH = _EXP_DIR / "receipts" / "phase9b_bs_naho_falsifier_receipt.json"

N_STATES: int = 4
N_STATE_SYNS: int = 3
N_CTX_SYNS: int = 2
N_OPS: int = 3
N_OP_SYNS: int = 3
N_BRIDGE_SYNS: int = 2
VOCAB_SIZE: int = (
    N_STATES * N_STATE_SYNS
    + 2 * N_STATES * N_CTX_SYNS
    + N_OPS * N_OP_SYNS
    + N_BRIDGE_SYNS
)  # 12 + 16 + 9 + 2 = 39
N_WORLDS: int = 16
WORLD_SEEDS: tuple[int, ...] = tuple(range(992000, 992000 + N_WORLDS))
FAMILYWISE_ALPHA: float = 0.01
N_PRIMARY_TESTS: int = 8
SILENCE_TICKS: int = 50
PHASE1_CYCLES: int = 18
PHASE2_REV_CYCLES: int = 4

# Non-Abelian S_4 generators on 4 states {0, 1, 2, 3}:
#   G0: 4-cycle (0->1->2->3->0), G1: swap (0<->1), G2: swap (1<->2) — EVERY pair (a != b) non-commuting!
OPS_FWD: dict[int, tuple[int, int, int, int]] = {
    0: (1, 2, 3, 0),
    1: (1, 0, 2, 3),
    2: (0, 2, 1, 3),
}
# Mid-stream reversed non-Abelian algebra: G0 -> G0^{-1}, G1 <-> G2 swapped!
OPS_REV: dict[int, tuple[int, int, int, int]] = {
    0: (3, 0, 1, 2),
    1: (0, 2, 1, 3),
    2: (1, 0, 2, 3),
}

BUNDLE_REL_PATHS: tuple[str, ...] = (
    "zero_nn/pure_geometric_substrate.py",
    "zero_nn/living_nonabelian_gauge_substrate.py",
    "tests/test_living_nonabelian_gauge_substrate.py",
    "experiments/phase9b_layer1_nonabelian_gauge/exp_phase9b_bs_naho_falsifier.py",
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


def _make_haar_reflection(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    ds = np.sign(np.diag(r))
    ds[ds == 0.0] = 1.0
    q = q * ds[None, :]
    if float(np.linalg.det(q)) > 0.0:
        q[:, 0] *= -1.0
    return np.ascontiguousarray(q, dtype=np.float64)


# ---------------------------------------------------------------------------
# External Competitor Baseline ONLY (NEVER Inside `zero_nn/`!)
# ---------------------------------------------------------------------------


class ExternalExact4GramCountCache:
    """
    External exact 2/3/4-gram surface count cache (`bi_cnt`, `tri_cnt`, `quad_cnt`) with Lidstone
    smoothing (`alpha = 0.25`) backing off `4-gram -> 3-gram -> 2-gram -> uniform`. Lives STRICTLY
    in this benchmark harness to verify `0`-count isolation and prove pure-geometric superiority!
    """

    def __init__(self, all_tokens: Sequence[str], *, smoothing: float = 0.25) -> None:
        self.all_tokens = list(all_tokens)
        self.vocab_size = len(self.all_tokens)
        self.smoothing = float(smoothing)
        self.bi_cnt: dict[str, dict[str, int]] = {}
        self.tri_cnt: dict[tuple[str, str], dict[str, int]] = {}
        self.quad_cnt: dict[tuple[str, str, str], dict[str, int]] = {}
        self._hist: list[str] = []

    def reset_episode_boundary(self) -> None:
        self._hist = []

    def observe(self, tok: str) -> None:
        t = str(tok)
        if len(self._hist) >= 1:
            row_b = self.bi_cnt.setdefault(self._hist[-1], {})
            row_b[t] = row_b.get(t, 0) + 1
        if len(self._hist) >= 2:
            row_t = self.tri_cnt.setdefault((self._hist[-2], self._hist[-1]), {})
            row_t[t] = row_t.get(t, 0) + 1
        if len(self._hist) >= 3:
            row_q = self.quad_cnt.setdefault((self._hist[-3], self._hist[-2], self._hist[-1]), {})
            row_q[t] = row_q.get(t, 0) + 1
        self._hist.append(t)

    def bigram_count(self, a: str, b: str) -> int:
        return int(self.bi_cnt.get(str(a), {}).get(str(b), 0))

    def trigram_count(self, a: str, b: str, c: str) -> int:
        return int(self.tri_cnt.get((str(a), str(b)), {}).get(str(c), 0))

    def quadgram_count(self, a: str, b: str, c: str, d: str) -> int:
        return int(self.quad_cnt.get((str(a), str(b), str(c)), {}).get(str(d), 0))

    def predict(self, ctx: Sequence[str]) -> dict[str, float]:
        row: dict[str, int] = {}
        if len(ctx) >= 3 and (ctx[-3], ctx[-2], ctx[-1]) in self.quad_cnt:
            row = self.quad_cnt[(ctx[-3], ctx[-2], ctx[-1])]
        elif len(ctx) >= 2 and (ctx[-2], ctx[-1]) in self.tri_cnt:
            row = self.tri_cnt[(ctx[-2], ctx[-1])]
        elif len(ctx) >= 1 and ctx[-1] in self.bi_cnt:
            row = self.bi_cnt[ctx[-1]]
        sm = self.smoothing
        tot = float(sum(row.values())) + sm * float(self.vocab_size)
        return {w: (float(row.get(w, 0)) + sm) / tot for w in self.all_tokens}


# ---------------------------------------------------------------------------
# World Tokenization & Curriculum Generator (`V = 0` Opaque Randomized IDs!)
# ---------------------------------------------------------------------------


def build_opaque_world_vocab(seed: int) -> dict[str, Any]:
    """Generate per-world randomized opaque external token IDs (`39` tokens, zero role hints!)."""
    rng = np.random.default_rng(int(seed) * 13 + 7)
    perm = rng.permutation(VOCAB_SIZE)
    labels = [f"w{seed}_tok{int(p):02d}" for p in perm]
    pos = 0
    states: list[list[str]] = []
    for _ in range(N_STATES):
        states.append(labels[pos : pos + N_STATE_SYNS])
        pos += N_STATE_SYNS
    ctx_l: list[list[str]] = []
    for _ in range(N_STATES):
        ctx_l.append(labels[pos : pos + N_CTX_SYNS])
        pos += N_CTX_SYNS
    ctx_r: list[list[str]] = []
    for _ in range(N_STATES):
        ctx_r.append(labels[pos : pos + N_CTX_SYNS])
        pos += N_CTX_SYNS
    ops: list[list[str]] = []
    for _ in range(N_OPS):
        ops.append(labels[pos : pos + N_OP_SYNS])
        pos += N_OP_SYNS
    bridges = labels[pos : pos + N_BRIDGE_SYNS]
    pos += N_BRIDGE_SYNS
    _require(pos == VOCAB_SIZE, f"Vocab mismatch: {pos} != {VOCAB_SIZE}")
    return {
        "all_tokens": labels,
        "states": states,
        "ctx_l": ctx_l,
        "ctx_r": ctx_r,
        "ops": ops,
        "bridges": bridges,
    }


def _stream_phase1(
    sub: LivingNonAbelianGaugeSubstrate,
    vocab: dict[str, Any],
    *,
    cache: Optional[ExternalExact4GramCountCache] = None,
    cycles: int = PHASE1_CYCLES,
) -> None:
    """
    Phase 1 blank-slate experience (strictly 1-step direct clauses + identity bridge + Matter context):
      - ZERO 2-step operator compositions ever shown!
      - ZERO `(G_a, G_b)` or `(G_b, BR)` bigrams ever shown!
      - Rare synonym `ops[g][2]` NEVER sees state `r = 3` (strictly `0` count on `(S_3, G_rare)`!)
    """
    states = vocab["states"]
    ctx_l = vocab["ctx_l"]
    ctx_r = vocab["ctx_r"]
    ops = vocab["ops"]
    bridges = vocab["bridges"]

    for cyc in range(cycles):
        # Matter context pass
        for r in range(N_STATES):
            for k in range(N_STATE_SYNS):
                seq_m = (ctx_l[r][(cyc + k) % N_CTX_SYNS], states[r][k], ctx_r[r][(cyc + k) % N_CTX_SYNS])
                sub.reset_episode_boundary()
                if cache is not None:
                    cache.reset_episode_boundary()
                for tok in seq_m:
                    sub.observe_blank_slate_token(tok, settle_steps=0)
                    if cache is not None:
                        cache.observe(tok)
        sub.step_geodesic_settle(2)

        # Identity bridge + 1-step direct non-Abelian operator pass
        for r in range(N_STATES):
            seq_br = (states[r][cyc % N_STATE_SYNS], bridges[(cyc + r) % N_BRIDGE_SYNS], states[r][(cyc + 1) % N_STATE_SYNS])
            sub.reset_episode_boundary()
            if cache is not None:
                cache.reset_episode_boundary()
            for tok in seq_br:
                sub.observe_blank_slate_token(tok, settle_steps=0)
                if cache is not None:
                    cache.observe(tok)

            for g in range(N_OPS):
                s_syn = (cyc + g) % N_STATE_SYNS
                # Rare synonym subtype 2 NEVER appears with state r=3!
                g_syn = 2 if (r in (0, 1, 2) and (cyc % 3 == 2)) else ((cyc + r) % 2)
                tgt_r = OPS_FWD[g][r]
                tgt_syn = (cyc + r + g + 1) % N_STATE_SYNS
                seq_op = (states[r][s_syn], ops[g][g_syn], states[tgt_r][tgt_syn])
                sub.reset_episode_boundary()
                if cache is not None:
                    cache.reset_episode_boundary()
                for tok in seq_op:
                    sub.observe_blank_slate_token(tok, settle_steps=0)
                    if cache is not None:
                        cache.observe(tok)
        sub.step_geodesic_settle(2)
    sub.step_geodesic_settle(8)


def _stream_phase2_reversal(
    sub: LivingNonAbelianGaugeSubstrate,
    vocab: dict[str, Any],
    *,
    cycles: int = PHASE2_REV_CYCLES,
) -> None:
    """
    Phase 2 mid-stream non-Abelian algebra reversal (`G0 -> G0^{-1}`, `G1 <-> G2`):
      - Seen ONLY on primary operator synonyms `v0, v1` (rare synonym `v2` NEVER appears during reversal!).
    """
    states = vocab["states"]
    ops = vocab["ops"]
    for cyc in range(cycles):
        for r in range(N_STATES):
            for g in range(N_OPS):
                s_syn = (cyc + g) % N_STATE_SYNS
                g_syn = (cyc + r) % 2
                tgt_r = OPS_REV[g][r]
                tgt_syn = (cyc + r + g + 1) % N_STATE_SYNS
                sub.reset_episode_boundary()
                for tok in (states[r][s_syn], ops[g][g_syn], states[tgt_r][tgt_syn]):
                    sub.observe_blank_slate_token(tok, settle_steps=0)
        sub.step_geodesic_settle(1)


def _eval_nonabelian_2step(
    sub: LivingNonAbelianGaugeSubstrate,
    vocab: dict[str, Any],
    ops_map: dict[int, tuple[int, int, int, int]],
    *,
    rare_syn_only: bool = False,
    cache: Optional[ExternalExact4GramCountCache] = None,
    **cut_kw: bool,
) -> dict[str, float]:
    """Evaluate strictly 0-count 2-step non-Abelian clauses `[s, g_a, g_b, br]` vs swapped `[s, g_b, g_a, br]`."""
    states = vocab["states"]
    ops = vocab["ops"]
    bridges = vocab["bridges"]

    r_list = [3] if rare_syn_only else list(range(N_STATES))
    nlls: list[float] = []
    hits: list[float] = []
    swaps: list[float] = []
    cache_nlls: list[float] = []
    cache_hits: list[float] = []
    max_bi_ab = 0
    max_bi_br = 0
    max_tri = 0
    max_quad = 0
    max_rare_s3 = 0

    for r in r_list:
        for a in range(N_OPS):
            for b in range(N_OPS):
                if a == b:
                    continue
                tgt_ab = ops_map[b][ops_map[a][r]]
                tgt_ba = ops_map[a][ops_map[b][r]]
                if tgt_ab == tgt_ba:
                    continue
                ga_tok = ops[a][2] if rare_syn_only else ops[a][1]
                gb_tok = ops[b][2] if rare_syn_only else ops[b][0]
                s_tok = states[r][2]
                br_tok = bridges[1]
                ctx_ab = [s_tok, ga_tok, gb_tok, br_tok]
                ctx_ba = [s_tok, gb_tok, ga_tok, br_tok]

                if cache is not None:
                    max_bi_ab = max(max_bi_ab, cache.bigram_count(ga_tok, gb_tok))
                    max_bi_br = max(max_bi_br, cache.bigram_count(gb_tok, br_tok))
                    max_tri = max(max_tri, cache.trigram_count(ga_tok, gb_tok, br_tok))
                    for tt in states[tgt_ab]:
                        max_quad = max(max_quad, cache.quadgram_count(ga_tok, gb_tok, br_tok, tt))
                    if rare_syn_only:
                        for sr_tok in states[3]:
                            max_rare_s3 = max(max_rare_s3, cache.bigram_count(sr_tok, ga_tok))
                    cp = cache.predict(ctx_ab)
                    c_rp = [sum(cp.get(t, 0.0) for t in states[rr]) for rr in range(N_STATES)]
                    cache_hits.append(1.0 if int(np.argmax(c_rp)) == tgt_ab else 0.0)
                    c_pt = max(sum(cp.get(t, 0.0) for t in states[tgt_ab]) / float(N_STATE_SYNS), 1e-12)
                    cache_nlls.append(-math.log(c_pt))

                ro_ab = sub.predict_pre_reveal(context_tokens=ctx_ab, **cut_kw)
                rp_ab = [sum(ro_ab.probs_by_token.get(t, 0.0) for t in states[rr]) for rr in range(N_STATES)]
                pred_ab = int(np.argmax(rp_ab))
                hits.append(1.0 if pred_ab == tgt_ab else 0.0)
                p_tgt = max(sum(ro_ab.probs_by_token.get(t, 0.0) for t in states[tgt_ab]) / float(N_STATE_SYNS), 1e-12)
                nlls.append(-math.log(p_tgt))

                ro_ba = sub.predict_pre_reveal(context_tokens=ctx_ba, **cut_kw)
                rp_ba = [sum(ro_ba.probs_by_token.get(t, 0.0) for t in states[rr]) for rr in range(N_STATES)]
                pred_ba = int(np.argmax(rp_ba))
                swaps.append(1.0 if pred_ab != pred_ba else 0.0)

    out: dict[str, float] = {
        "n_probes": float(len(nlls)),
        "mean_nll": float(np.mean(nlls)),
        "role_acc": float(np.mean(hits)),
        "swap_sep": float(np.mean(swaps)),
    }
    if cache is not None:
        out["cache_mean_nll"] = float(np.mean(cache_nlls))
        out["cache_role_acc"] = float(np.mean(cache_hits))
        out["max_bi_ga_gb"] = float(max_bi_ab)
        out["max_bi_gb_br"] = float(max_bi_br)
        out["max_tri"] = float(max_tri)
        out["max_quad"] = float(max_quad)
        out["max_rare_s3_bi"] = float(max_rare_s3)
    return out


# ---------------------------------------------------------------------------
# Single-World Execution (`workers = 1`)
# ---------------------------------------------------------------------------


def run_single_world(seed: int) -> dict[str, Any]:
    vocab = build_opaque_world_vocab(seed)
    dim = 16
    cfg_live = LivingNonAbelianGaugeConfig(dim=dim)
    cfg_frozen = LivingNonAbelianGaugeConfig(dim=dim, frozen_body=True)
    cfg_single = LivingNonAbelianGaugeConfig(dim=dim, single_global_u_only=True)
    cfg_abelian = LivingNonAbelianGaugeConfig(dim=dim, commuting_abelian_mode=True)
    cfg_no_gclr = LivingNonAbelianGaugeConfig(dim=dim, eta_k_gauge=0.0, gauge_pool_strength=0.0)
    cfg_oneway = LivingNonAbelianGaugeConfig(dim=dim, alpha_s2f=0.0, alpha_gauge_s2f=0.0)
    cfg_ungated = LivingNonAbelianGaugeConfig(dim=dim, use_surprise_gate_on_s2f=False)

    sub_live = LivingNonAbelianGaugeSubstrate(config=cfg_live, seed=seed, opaque_salt_seed=seed + 10000)
    cache = ExternalExact4GramCountCache(vocab["all_tokens"])
    _stream_phase1(sub_live, vocab, cache=cache)

    # Gate A purity & live transplant
    purity = audit_living_nonabelian_gauge_purity(sub_live)
    donor_dig = sub_live.state_digest()
    recipient = LivingNonAbelianGaugeSubstrate(config=cfg_live, seed=seed + 7777, opaque_salt_seed=seed + 17777)
    recipient.transplant_living_state_from(sub_live)
    transplant_donor_zero_bit = sub_live.state_digest() == donor_dig
    transplant_exact_copy = recipient.state_digest() == donor_dig

    # Unsupervised Matter vs Gauge separation
    def _idx(t: str) -> int:
        return sub_live.tok2idx[sub_live._external_to_opaque[t]]

    max_matter_gamma = max(float(sub_live.gamma_gauge[_idx(t)]) for r in range(N_STATES) for t in vocab["states"][r])
    min_gauge_gamma = min(float(sub_live.gamma_gauge[_idx(t)]) for g in range(N_OPS) for t in vocab["ops"][g])
    min_bridge_gamma = min(float(sub_live.gamma_gauge[_idx(t)]) for t in vocab["bridges"])

    # Phase 1 evaluations (live + cut_holo_gauge + rare-synonym + cache)
    ev_live = _eval_nonabelian_2step(sub_live, vocab, OPS_FWD, cache=cache)
    dig_pre_cut = sub_live.state_digest()
    ev_cut_holo = _eval_nonabelian_2step(sub_live, vocab, OPS_FWD, cut_holo_gauge=True)
    cut_holo_zero_bit = sub_live.state_digest() == dig_pre_cut
    ev_rare_live = _eval_nonabelian_2step(sub_live, vocab, OPS_FWD, rare_syn_only=True, cache=cache)

    # Matched control arms
    sub_frozen = LivingNonAbelianGaugeSubstrate(config=cfg_frozen, seed=seed, opaque_salt_seed=seed + 10000)
    _stream_phase1(sub_frozen, vocab)
    ev_frozen = _eval_nonabelian_2step(sub_frozen, vocab, OPS_FWD)

    sub_single = LivingNonAbelianGaugeSubstrate(config=cfg_single, seed=seed, opaque_salt_seed=seed + 10000)
    _stream_phase1(sub_single, vocab)
    ev_single = _eval_nonabelian_2step(sub_single, vocab, OPS_FWD)

    sub_abelian = LivingNonAbelianGaugeSubstrate(config=cfg_abelian, seed=seed, opaque_salt_seed=seed + 10000)
    _stream_phase1(sub_abelian, vocab)
    ev_abelian = _eval_nonabelian_2step(sub_abelian, vocab, OPS_FWD)

    sub_no_gclr = LivingNonAbelianGaugeSubstrate(config=cfg_no_gclr, seed=seed, opaque_salt_seed=seed + 10000)
    _stream_phase1(sub_no_gclr, vocab)
    ev_rare_no_gclr = _eval_nonabelian_2step(sub_no_gclr, vocab, OPS_FWD, rare_syn_only=True)

    # 50-tick silence retention: two-way vs one-way
    sub_sil_2w = sub_live.clone()
    sub_sil_2w.step_quiet_silence(SILENCE_TICKS)
    ev_sil_2w = _eval_nonabelian_2step(sub_sil_2w, vocab, OPS_FWD)

    sub_oneway = LivingNonAbelianGaugeSubstrate(config=cfg_oneway, seed=seed, opaque_salt_seed=seed + 10000)
    _stream_phase1(sub_oneway, vocab)
    sub_oneway.step_quiet_silence(SILENCE_TICKS)
    ev_sil_1w = _eval_nonabelian_2step(sub_oneway, vocab, OPS_FWD)

    # Phase 2 non-Abelian algebra reversal: surprise-gated vs ungated lock-in
    sub_rev_gated = sub_live.clone()
    _stream_phase2_reversal(sub_rev_gated, vocab)
    ev_rev_gated = _eval_nonabelian_2step(sub_rev_gated, vocab, OPS_REV)
    ev_rev_rare_gated = _eval_nonabelian_2step(sub_rev_gated, vocab, OPS_REV, rare_syn_only=True)

    sub_ungated = LivingNonAbelianGaugeSubstrate(config=cfg_ungated, seed=seed, opaque_salt_seed=seed + 10000)
    _stream_phase1(sub_ungated, vocab)
    _stream_phase2_reversal(sub_ungated, vocab)
    ev_rev_ungated = _eval_nonabelian_2step(sub_ungated, vocab, OPS_REV)

    # Disposable-clone non-Abelian holonomy perturbation probe (`0`-bit parent immutability!)
    dig_pre_probe = sub_live.state_digest()
    comm_disps_live: list[float] = []
    comm_disps_ab: list[float] = []
    comm_frobs_live: list[float] = []
    comm_frobs_ab: list[float] = []
    max_antisym_err = 0.0
    for a, b in ((0, 1), (1, 2), (0, 2)):
        s_tok = vocab["states"][0][2]
        ref_tok = vocab["states"][OPS_FWD[b][OPS_FWD[a][0]]][0]
        p_ab = sub_live.probe_nonabelian_holonomy_clone(s_tok, vocab["ops"][a][1], vocab["ops"][b][0], ref_tok)
        p_ba = sub_live.probe_nonabelian_holonomy_clone(s_tok, vocab["ops"][b][0], vocab["ops"][a][1], ref_tok)
        p_ab_ctrl = sub_abelian.probe_nonabelian_holonomy_clone(s_tok, vocab["ops"][a][1], vocab["ops"][b][0], ref_tok)
        comm_disps_live.append(p_ab["commutator_displacement"])
        comm_frobs_live.append(p_ab["matrix_commutator_frob"])
        comm_disps_ab.append(p_ab_ctrl["commutator_displacement"])
        comm_frobs_ab.append(p_ab_ctrl["matrix_commutator_frob"])
        max_antisym_err = max(max_antisym_err, abs(p_ab["signed_handedness"] + p_ba["signed_handedness"]))
    probe_zero_bit = sub_live.state_digest() == dig_pre_probe

    # Mid-stream Haar det(Q) = -1 reflection covariance + ReafferentCut check
    q_refl = _make_haar_reflection(dim, seed=seed + 55555)
    sa = sub_live.clone()
    sb = sub_live.clone()
    sb.apply_orthogonal_frame(q_refl)
    for tok in (vocab["states"][1][0], vocab["ops"][0][0], vocab["states"][2][1]):
        sa.observe_blank_slate_token(tok, settle_steps=1)
        sb.observe_blank_slate_token(tok, settle_steps=1)
    probe_ctx = [vocab["states"][0][2], vocab["ops"][0][1], vocab["ops"][1][0], vocab["bridges"][1]]
    ra = sa.predict_pre_reveal(context_tokens=probe_ctx)
    rb = sb.predict_pre_reveal(context_tokens=probe_ctx)
    refl_max_dp = max(abs(ra.probs_by_token[k] - rb.probs_by_token[k]) for k in ra.probs_by_token)
    pa_r = sa.probe_nonabelian_holonomy_clone(vocab["states"][0][2], vocab["ops"][0][1], vocab["ops"][1][0], vocab["states"][0][0])
    pb_r = sb.probe_nonabelian_holonomy_clone(vocab["states"][0][2], vocab["ops"][0][1], vocab["ops"][1][0], vocab["states"][0][0])
    refl_max_dprobe = abs(pa_r["signed_handedness"] - pb_r["signed_handedness"])
    birth_gram_match = sa.same_birth_receipt()["birth_gram_sha256"] == sb.same_birth_receipt()["birth_gram_sha256"]

    # Hard ReafferentCut check on clone
    rc = sub_live.clone()
    z_pre = rc.Z.copy()
    h_pre = rc.C_fast.copy()
    rc.observe_blank_slate_token("reafferent_self_echo_unseen", is_self_emitted=True)
    reafferent_zero_bit = bool(
        rc.vocab_size == sub_live.vocab_size
        and np.array_equal(rc.Z, z_pre)
        and np.array_equal(rc.C_fast, h_pre)
    )

    return {
        "seed": int(seed),
        "purity_gate_a_passed": bool(purity["purity_gate_a_passed"]),
        "transplant_donor_zero_bit": bool(transplant_donor_zero_bit),
        "transplant_exact_copy": bool(transplant_exact_copy),
        "max_k_mat_cons_err": float(max(sub_live.max_k_mat_conservation_err, sub_rev_gated.max_k_mat_conservation_err)),
        "max_k_gauge_cons_err": float(max(sub_live.max_k_gauge_conservation_err, sub_rev_gated.max_k_gauge_conservation_err)),
        "max_matter_gamma": float(max_matter_gamma),
        "min_gauge_gamma": float(min_gauge_gamma),
        "min_bridge_gamma": float(min_bridge_gamma),
        "zero_count_audit": {
            "max_bi_ga_gb": int(ev_live["max_bi_ga_gb"]),
            "max_bi_gb_br": int(ev_live["max_bi_gb_br"]),
            "max_tri": int(ev_live["max_tri"]),
            "max_quad": int(ev_live["max_quad"]),
            "max_rare_s3_bi": int(ev_rare_live["max_rare_s3_bi"]),
        },
        "phase1_live_2step": {k: ev_live[k] for k in ("mean_nll", "role_acc", "swap_sep")},
        "phase1_cut_holo_2step": {k: ev_cut_holo[k] for k in ("mean_nll", "role_acc", "swap_sep")},
        "cut_holo_zero_bit": bool(cut_holo_zero_bit),
        "phase1_frozen_2step": {k: ev_frozen[k] for k in ("mean_nll", "role_acc", "swap_sep")},
        "phase1_cache_2step": {"mean_nll": ev_live["cache_mean_nll"], "role_acc": ev_live["cache_role_acc"]},
        "phase1_single_u_2step": {k: ev_single[k] for k in ("mean_nll", "role_acc", "swap_sep")},
        "phase1_abelian_2step": {k: ev_abelian[k] for k in ("mean_nll", "role_acc", "swap_sep")},
        "phase1_rare_s3_live": {k: ev_rare_live[k] for k in ("mean_nll", "role_acc", "swap_sep")},
        "phase1_rare_s3_no_gclr": {k: ev_rare_no_gclr[k] for k in ("mean_nll", "role_acc", "swap_sep")},
        "silence50_twoway": {k: ev_sil_2w[k] for k in ("mean_nll", "role_acc", "swap_sep")},
        "silence50_oneway": {k: ev_sil_1w[k] for k in ("mean_nll", "role_acc", "swap_sep")},
        "phase2_rev_gated": {k: ev_rev_gated[k] for k in ("mean_nll", "role_acc", "swap_sep")},
        "phase2_rev_rare_gated": {k: ev_rev_rare_gated[k] for k in ("mean_nll", "role_acc", "swap_sep")},
        "phase2_rev_ungated": {k: ev_rev_ungated[k] for k in ("mean_nll", "role_acc", "swap_sep")},
        "clone_holonomy_probe": {
            "live_mean_comm_disp": float(np.mean(comm_disps_live)),
            "live_mean_comm_frob": float(np.mean(comm_frobs_live)),
            "abelian_mean_comm_disp": float(np.mean(comm_disps_ab)),
            "abelian_mean_comm_frob": float(np.mean(comm_frobs_ab)),
            "max_antisym_err": float(max_antisym_err),
            "probe_zero_bit": bool(probe_zero_bit),
        },
        "reflection_audit": {
            "det_q": float(np.linalg.det(q_refl)),
            "max_dp": float(refl_max_dp),
            "max_dprobe": float(refl_max_dprobe),
            "birth_gram_match": bool(birth_gram_match),
        },
        "reafferent_zero_bit": bool(reafferent_zero_bit),
    }


# ---------------------------------------------------------------------------
# Summary, Gates A/B/C & Exact Exhaustive Holm-Bonferroni Recomputation
# ---------------------------------------------------------------------------


def evaluate_from_world_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    _require(n == N_WORLDS, f"Expected {N_WORLDS} worlds, got {n}")
    seeds = [int(r["seed"]) for r in rows]
    _require(seeds == list(WORLD_SEEDS), f"Seed schedule mismatch: {seeds}")

    # Gate A
    gate_a_purity_all = all(bool(r["purity_gate_a_passed"]) for r in rows)
    gate_a_transplant_all = all(bool(r["transplant_donor_zero_bit"] and r["transplant_exact_copy"]) for r in rows)
    gate_a_passed = gate_a_purity_all and gate_a_transplant_all

    # Paired contrasts for exact exhaustive 2^16 Holm-Bonferroni (alpha = 0.01)
    diffs_by_h: dict[str, list[float]] = {
        "H1_2step_vs_frozen_nll": [
            float(r["phase1_frozen_2step"]["mean_nll"]) - float(r["phase1_live_2step"]["mean_nll"]) for r in rows
        ],
        "H2_2step_vs_ngram_cache_nll": [
            float(r["phase1_cache_2step"]["mean_nll"]) - float(r["phase1_live_2step"]["mean_nll"]) for r in rows
        ],
        "H3_2step_vs_single_global_u_nll": [
            float(r["phase1_single_u_2step"]["mean_nll"]) - float(r["phase1_live_2step"]["mean_nll"]) for r in rows
        ],
        "H4_2step_vs_commuting_abelian_nll": [
            float(r["phase1_abelian_2step"]["mean_nll"]) - float(r["phase1_live_2step"]["mean_nll"]) for r in rows
        ],
        "H5_rare_s3_vs_no_gauge_clr_nll": [
            float(r["phase1_rare_s3_no_gclr"]["mean_nll"]) - float(r["phase1_rare_s3_live"]["mean_nll"]) for r in rows
        ],
        "H6_silence50_twoway_vs_oneway_nll": [
            float(r["silence50_oneway"]["mean_nll"]) - float(r["silence50_twoway"]["mean_nll"]) for r in rows
        ],
        "H7_reversal_gated_vs_ungated_nll": [
            float(r["phase2_rev_ungated"]["mean_nll"]) - float(r["phase2_rev_gated"]["mean_nll"]) for r in rows
        ],
        "H8_clone_holonomy_commutator_vs_abelian": [
            float(r["clone_holonomy_probe"]["live_mean_comm_disp"])
            - float(r["clone_holonomy_probe"]["abelian_mean_comm_disp"])
            for r in rows
        ],
    }

    raw_p = {k: exact_exhaustive_signflip_pvalue(v) for k, v in diffs_by_h.items()}
    holm_p = holm_bonferroni(raw_p)

    alpha_bonf = FAMILYWISE_ALPHA / float(N_PRIMARY_TESTS)
    z_star = _norm_ppf(1.0 - alpha_bonf)
    t_star = _student_t_ppf_upper(alpha_bonf, df=n - 1)

    tests_summary: dict[str, Any] = {}
    min_sim_lb_t = float("inf")
    all_holm_pass = True
    for name, vals in diffs_by_h.items():
        arr = np.asarray(vals, dtype=np.float64)
        mean_v = float(np.mean(arr))
        sd_v = float(np.std(arr, ddof=1)) if n > 1 else 0.0
        se_v = sd_v / math.sqrt(float(n))
        d_v = mean_v / max(sd_v, 1e-12)
        t_v = mean_v / max(se_v, 1e-12)
        lb_t = mean_v - t_star * se_v
        n_pos = int(np.sum(arr > 0.0))
        passed = bool((holm_p[name] < FAMILYWISE_ALPHA) and (mean_v > 0.0) and (n_pos >= n - 1))
        if not passed:
            all_holm_pass = False
        min_sim_lb_t = min(min_sim_lb_t, lb_t)
        tests_summary[name] = {
            "mean_diff": mean_v,
            "sd_diff": sd_v,
            "cohens_d": d_v,
            "t_stat": t_v,
            "sim_lb_t": lb_t,
            "n_positive": n_pos,
            "raw_p_exhaustive": raw_p[name],
            "p_holm": holm_p[name],
            "passed": passed,
        }

    # Universal invariants
    zero_count_ok = all(
        r["zero_count_audit"]["max_bi_ga_gb"] == 0
        and r["zero_count_audit"]["max_bi_gb_br"] == 0
        and r["zero_count_audit"]["max_tri"] == 0
        and r["zero_count_audit"]["max_quad"] == 0
        and r["zero_count_audit"]["max_rare_s3_bi"] == 0
        for r in rows
    )
    max_k_mat_err = max(float(r["max_k_mat_cons_err"]) for r in rows)
    max_k_gauge_err = max(float(r["max_k_gauge_cons_err"]) for r in rows)
    max_matter_gamma = max(float(r["max_matter_gamma"]) for r in rows)
    min_gauge_gamma = min(float(r["min_gauge_gamma"]) for r in rows)
    min_bridge_gamma = min(float(r["min_bridge_gamma"]) for r in rows)
    max_refl_dp = max(float(r["reflection_audit"]["max_dp"]) for r in rows)
    max_refl_dprobe = max(float(r["reflection_audit"]["max_dprobe"]) for r in rows)
    birth_gram_all = all(bool(r["reflection_audit"]["birth_gram_match"]) for r in rows)
    max_antisym_err = max(float(r["clone_holonomy_probe"]["max_antisym_err"]) for r in rows)
    max_ab_comm_frob = max(float(r["clone_holonomy_probe"]["abelian_mean_comm_frob"]) for r in rows)
    all_zero_bit = all(
        bool(r["cut_holo_zero_bit"] and r["clone_holonomy_probe"]["probe_zero_bit"] and r["reafferent_zero_bit"])
        for r in rows
    )
    mean_live_acc = float(np.mean([r["phase1_live_2step"]["role_acc"] for r in rows]))
    mean_cut_holo_acc = float(np.mean([r["phase1_cut_holo_2step"]["role_acc"] for r in rows]))
    cut_holo_drop = mean_live_acc - mean_cut_holo_acc

    invariants = {
        "zero_count_isolation_ok": bool(zero_count_ok),
        "max_k_mat_cons_err": float(max_k_mat_err),
        "max_k_gauge_cons_err": float(max_k_gauge_err),
        "max_matter_gamma": float(max_matter_gamma),
        "min_gauge_gamma": float(min_gauge_gamma),
        "min_bridge_gamma": float(min_bridge_gamma),
        "max_refl_dp": float(max_refl_dp),
        "max_refl_dprobe": float(max_refl_dprobe),
        "birth_gram_match_all": bool(birth_gram_all),
        "max_antisym_err": float(max_antisym_err),
        "max_abelian_comm_frob": float(max_ab_comm_frob),
        "all_zero_bit_restores_ok": bool(all_zero_bit),
        "cut_holo_gauge_acc_drop": float(cut_holo_drop),
    }
    invariants_passed = bool(
        zero_count_ok
        and max_k_mat_err <= 1e-12
        and max_k_gauge_err <= 1e-12
        and max_matter_gamma <= 0.15
        and min_gauge_gamma >= 0.85
        and min_bridge_gamma >= 0.85
        and max_refl_dp <= 1e-11
        and max_refl_dprobe <= 1e-11
        and birth_gram_all
        and max_antisym_err <= 1e-13
        and max_ab_comm_frob <= 1e-12
        and all_zero_bit
        and cut_holo_drop >= 0.50
    )

    gate_b_passed = bool(all_holm_pass and invariants_passed)

    # Gate C: Exact analytical ceilings & paired power
    frozen_ceiling = math.log(float(VOCAB_SIZE))
    cache_state_ceiling = math.log(float(N_STATES * N_STATE_SYNS))
    geo_role_ceiling = math.log(float(N_STATE_SYNS))
    headroom_vs_state_uniform = cache_state_ceiling - geo_role_ceiling
    gate_c_passed = bool(min_sim_lb_t > 0.0 and headroom_vs_state_uniform > 1.0)

    arm_means = {
        "phase1_live_2step_nll": float(np.mean([r["phase1_live_2step"]["mean_nll"] for r in rows])),
        "phase1_live_2step_acc": mean_live_acc,
        "phase1_live_2step_swap_sep": float(np.mean([r["phase1_live_2step"]["swap_sep"] for r in rows])),
        "phase1_cut_holo_acc": mean_cut_holo_acc,
        "phase1_frozen_2step_nll": float(np.mean([r["phase1_frozen_2step"]["mean_nll"] for r in rows])),
        "phase1_frozen_2step_acc": float(np.mean([r["phase1_frozen_2step"]["role_acc"] for r in rows])),
        "phase1_cache_2step_nll": float(np.mean([r["phase1_cache_2step"]["mean_nll"] for r in rows])),
        "phase1_cache_2step_acc": float(np.mean([r["phase1_cache_2step"]["role_acc"] for r in rows])),
        "phase1_single_u_2step_nll": float(np.mean([r["phase1_single_u_2step"]["mean_nll"] for r in rows])),
        "phase1_single_u_2step_acc": float(np.mean([r["phase1_single_u_2step"]["role_acc"] for r in rows])),
        "phase1_abelian_2step_nll": float(np.mean([r["phase1_abelian_2step"]["mean_nll"] for r in rows])),
        "phase1_abelian_2step_acc": float(np.mean([r["phase1_abelian_2step"]["role_acc"] for r in rows])),
        "phase1_abelian_2step_swap_sep": float(np.mean([r["phase1_abelian_2step"]["swap_sep"] for r in rows])),
        "phase1_rare_s3_live_nll": float(np.mean([r["phase1_rare_s3_live"]["mean_nll"] for r in rows])),
        "phase1_rare_s3_live_acc": float(np.mean([r["phase1_rare_s3_live"]["role_acc"] for r in rows])),
        "phase1_rare_s3_no_gclr_nll": float(np.mean([r["phase1_rare_s3_no_gclr"]["mean_nll"] for r in rows])),
        "phase1_rare_s3_no_gclr_acc": float(np.mean([r["phase1_rare_s3_no_gclr"]["role_acc"] for r in rows])),
        "silence50_twoway_nll": float(np.mean([r["silence50_twoway"]["mean_nll"] for r in rows])),
        "silence50_twoway_acc": float(np.mean([r["silence50_twoway"]["role_acc"] for r in rows])),
        "silence50_oneway_nll": float(np.mean([r["silence50_oneway"]["mean_nll"] for r in rows])),
        "silence50_oneway_acc": float(np.mean([r["silence50_oneway"]["role_acc"] for r in rows])),
        "phase2_rev_gated_nll": float(np.mean([r["phase2_rev_gated"]["mean_nll"] for r in rows])),
        "phase2_rev_gated_acc": float(np.mean([r["phase2_rev_gated"]["role_acc"] for r in rows])),
        "phase2_rev_rare_gated_acc": float(np.mean([r["phase2_rev_rare_gated"]["role_acc"] for r in rows])),
        "phase2_rev_ungated_nll": float(np.mean([r["phase2_rev_ungated"]["mean_nll"] for r in rows])),
        "phase2_rev_ungated_acc": float(np.mean([r["phase2_rev_ungated"]["role_acc"] for r in rows])),
        "clone_live_comm_disp": float(np.mean([r["clone_holonomy_probe"]["live_mean_comm_disp"] for r in rows])),
        "clone_live_comm_frob": float(np.mean([r["clone_holonomy_probe"]["live_mean_comm_frob"] for r in rows])),
    }

    return {
        "gate_a_purity_and_transplant": {
            "passed": bool(gate_a_passed),
            "purity_all_worlds": bool(gate_a_purity_all),
            "transplant_all_worlds": bool(gate_a_transplant_all),
        },
        "gate_b_nonabelian_order_and_invariants": {
            "passed": bool(gate_b_passed),
            "all_holm_passed": bool(all_holm_pass),
            "invariants_passed": bool(invariants_passed),
            "invariants": invariants,
            "holm_tests": tests_summary,
        },
        "gate_c_analytical_ceiling_and_power": {
            "passed": bool(gate_c_passed),
            "vocab_size": VOCAB_SIZE,
            "frozen_ceiling_nats": float(frozen_ceiling),
            "cache_state_uniform_ceiling_nats": float(cache_state_ceiling),
            "pure_geo_role_ceiling_nats": float(geo_role_ceiling),
            "headroom_vs_state_uniform_nats": float(headroom_vs_state_uniform),
            "alpha_familywise": FAMILYWISE_ALPHA,
            "alpha_bonferroni": float(alpha_bonf),
            "z_star": float(z_star),
            "t_star_df15": float(t_star),
            "min_simultaneous_lb_t": float(min_sim_lb_t),
        },
        "arm_means": arm_means,
        "all_gates_passed": bool(gate_a_passed and gate_b_passed and gate_c_passed),
    }


def run_benchmark(*, out_path: Path, allow_dirty: bool = False) -> dict[str, Any]:
    git_info = get_git_info()
    if (not allow_dirty) and (not git_info["git_clean"]):
        raise RuntimeError("Refusing confirmatory BS-NAHO run on dirty git tree (commit source first!)")
    manifest, bundle_sha = compute_bundle_manifest()

    rows = [run_single_world(seed) for seed in WORLD_SEEDS]
    summary = evaluate_from_world_rows(rows)

    receipt: dict[str, Any] = {
        "schema": "cartan.phase9b.layer1_bs_naho_falsifier_receipt.v1",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "workers": 1,
        "python_optimize_flag": int(sys.flags.optimize),
        "rust_u7_layer1_spec": RUST_U7_LAYER1_GAUGE_SPEC,
        "git_head": git_info["git_head"],
        "git_branch": git_info["git_branch"],
        "git_clean_at_run": bool(git_info["git_clean"]),
        "pre_run_bundle_manifest": manifest,
        "pre_run_bundle_sha256": bundle_sha,
        "world_seeds": list(WORLD_SEEDS),
        "summary": summary,
        "worlds": rows,
    }
    _check_all_finite(receipt)
    verify_zero_path_leaks(receipt)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    out_path.write_text(payload, encoding="utf-8")
    digest = _sha256_file(out_path)
    out_path.with_suffix(out_path.suffix + ".sha256").write_text(f"{digest}  {out_path.name}\n", encoding="utf-8")
    return receipt


def verify_receipt(receipt_path: Path, *, require_clean: bool = False) -> None:
    _require(receipt_path.is_file(), f"Missing receipt: {receipt_path}")
    sidecar = receipt_path.with_suffix(receipt_path.suffix + ".sha256")
    _require(sidecar.is_file(), f"Missing sidecar: {sidecar}")
    expected_sha = sidecar.read_text(encoding="utf-8").strip().split()[0]
    actual_sha = _sha256_file(receipt_path)
    _require(actual_sha == expected_sha, f"SHA-256 mismatch: {actual_sha} != {expected_sha}")

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    _require(receipt.get("schema") == "cartan.phase9b.layer1_bs_naho_falsifier_receipt.v1", "Bad receipt schema")
    _require(int(receipt.get("workers", -1)) == 1, "Receipt must be workers=1")
    _check_all_finite(receipt)
    verify_zero_path_leaks(receipt)

    if require_clean:
        _require(bool(receipt.get("git_clean_at_run")), "Receipt was NOT produced from a clean git HEAD!")

    manifest, bundle_sha = compute_bundle_manifest()
    _require(receipt.get("pre_run_bundle_sha256") == bundle_sha, "pre_run_bundle_sha256 mismatch against current source!")
    _require(receipt.get("pre_run_bundle_manifest") == manifest, "pre_run_bundle_manifest mismatch!")

    recomputed = evaluate_from_world_rows(receipt["worlds"])
    stored = receipt["summary"]
    _require(
        json.dumps(recomputed, sort_keys=True) == json.dumps(stored, sort_keys=True),
        "Recomputed summary does NOT bit-match stored summary!",
    )
    _require(bool(recomputed["all_gates_passed"]), "Receipt summary did NOT pass all gates!")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 9B Layer 1 BS-NAHO Open-Bench Falsifier")
    ap.add_argument("--out", type=Path, default=DEFAULT_RECEIPT_PATH)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--verify-receipt", type=Path, default=None)
    ap.add_argument("--require-clean", action="store_true")
    args = ap.parse_args(argv)

    if args.verify_receipt is not None:
        verify_receipt(args.verify_receipt, require_clean=bool(args.require_clean))
        print(f"PHASE9B_BS_NAHO_RECEIPT_VERIFIED_OK sha256={_sha256_file(args.verify_receipt)}")
        return 0

    receipt = run_benchmark(out_path=args.out, allow_dirty=bool(args.allow_dirty))
    s = receipt["summary"]
    am = s["arm_means"]
    print(
        f"ALL_GATES_PASSED={s['all_gates_passed']} "
        f"(A={s['gate_a_purity_and_transplant']['passed']}, "
        f"B={s['gate_b_nonabelian_order_and_invariants']['passed']}, "
        f"C={s['gate_c_analytical_ceiling_and_power']['passed']})"
    )
    print(
        f"Phase1 2-step acc: live={am['phase1_live_2step_acc']*100:.1f}% (nll={am['phase1_live_2step_nll']:.3f}) | "
        f"frozen={am['phase1_frozen_2step_acc']*100:.1f}% | cache={am['phase1_cache_2step_acc']*100:.1f}% | "
        f"single_u={am['phase1_single_u_2step_acc']*100:.1f}% | abelian={am['phase1_abelian_2step_acc']*100:.1f}%"
    )
    print(
        f"Rare-S3: live={am['phase1_rare_s3_live_acc']*100:.1f}% vs no_gclr={am['phase1_rare_s3_no_gclr_acc']*100:.1f}% | "
        f"Sil50: 2w={am['silence50_twoway_acc']*100:.1f}% vs 1w={am['silence50_oneway_acc']*100:.1f}% | "
        f"Rev: gated={am['phase2_rev_gated_acc']*100:.1f}% (rare={am['phase2_rev_rare_gated_acc']*100:.1f}%) "
        f"vs ungated={am['phase2_rev_ungated_acc']*100:.1f}%"
    )
    return 0 if s["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
