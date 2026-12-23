#!/usr/bin/env python3
"""
Experiment ZN-H3 — Living Pure-Physics "External Hippocampus" for a Frozen Open LLM
====================================================================================

Closes the exact causal gap between ZN-H1 (autonomous living CliffordCLR
reversal adaptation on streams) and ZN-H2 (live 5-architecture LLM steering
behind a frozen Procrustes bridge R in O(D), where one-shot known-fact edits
matched direct static replacement).

Architecture & Strict Causal Rules:
  - ZERO neural networks in the external hippocampus (pure supercritical
    `CliffordCLR` bond ODE on the Born amplitude Hankel manifold).
  - ZERO LLM weight updates, ZERO Procrustes `R` refitting (`anchor_drift == 0.0`
    at every single stream tick `t = 1..60`), and ZERO prompt-context stuffing
    (the frozen LLM's prompt is ALWAYS the identical tiny question-blind prefix
    `SHARED_PROMPT_PREFIX`, verified `max_subject_prefix_causal_invariance_diff == 0.0`).
  - Unannounced 3-phase noisy world-fact streams (`T = 60` ticks: Phase 1 ->
    unannounced reversal Phase 2 -> unannounced second reversal / restoration
    Phase 3) with `15%` ambient distractor noise AND randomized 2-tick coherent
    false-rumor bursts inside each phase.
  - Compares `living_clr` (`r_coord = 4.0`, exact pitchfork threshold `c_crit = 0.50`)
    directly against SIX non-strawman baselines stepped on the IDENTICAL stream:
      1. `linear_ema`       — matched exponential filter using the IDENTICAL `c(t)`
      2. `argmax_ema`       — hard argmax on the IDENTICAL `c(t)`
      3. `direct_overwrite` — instant one-shot replacement (the ZN-H2 Test 2 baseline)
      4. `win5_majority`    — candid discrete 5-tick ring-buffer majority baseline
      5. `ungated_additive` — additive plasticity without pitchfork threshold (dry-run)
      6. `frozen_dK_zero`   — static frozen donor (`dK/dt = 0`)
      7. `haar_random`      — random orthogonal rotation `R_haar` control
    plus `full_entity_swap` collateral-retention control on untouched branches!

Modes:
  --mode dry-run   : Deterministic pure-NumPy 16-world nonlinear synthetic
                     recipient benchmark with exact paired sign-flip &
                     Holm-Bonferroni p-values (`-IB == -IBO` 0-byte parity).
  --mode live-llm  : Runs live on frozen open LLMs (e.g. `Meta-Llama-3.1-8B` L7
                     and `Qwen/Qwen2.5-7B` L8 on Apple MPS / CUDA) using full
                     multi-token conditional log-probabilities and word-boundary
                     alias matching.

Runtime Purity:
  - ZERO bare `assert`s, ZERO `scipy`/`sklearn`, ZERO workstation path leaks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_SCRIPT_PATH = Path(__file__).resolve()
_EXP_DIR = _SCRIPT_PATH.parent
_REPO_ROOT = _EXP_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.zn_h2_multibranch_steering.exp_zn_h2_multibranch_steering import (
    ALL_RELATIONS,
    CANON_LAYERS,
    COUNTRY_COHORT,
    DEFAULT_MODEL_REPOS,
    DONOR_EXPLICIT_RELATIONS,
    PROMPT_TEMPLATES,
    SHARED_PROMPT_PREFIX,
    LivingEntityAttributeHankelCore,
    RigidCenteredShellMap,
    _extract_hidden,
    _locate_subject_last_token_idx,
    _match_aliases,
    _norm_rows,
    _norm_vec,
    _replace_hidden,
    _select_device,
    validate_cohort_and_pairs,
)
from zero_nn.hankel_realization import (
    sample_haar_orthogonal,
)
from zero_nn.living_hippocampus import (
    CONTROLLER_NAMES,
    HippocampusControllerSuite,
    LivingHippocampusConfig,
    apply_relation_weights_to_donor_vector,
    generate_three_phase_noisy_stream,
)
from zero_nn.path_hygiene import verify_zero_path_leaks

DEFAULT_DRYRUN_RECEIPT = _EXP_DIR / "receipts" / "zn_h3_dryrun_receipt.json"
DEFAULT_LIVE_RECEIPT = _EXP_DIR / "receipts" / "zn_h3_live_llm_receipt.json"

BUNDLE_REL_PATHS: Tuple[str, ...] = (
    "zero_nn/hankel_realization.py",
    "zero_nn/living_hippocampus.py",
    "experiments/zn_h2_multibranch_steering/exp_zn_h2_multibranch_steering.py",
    "experiments/zn_h3_living_hippocampus/exp_zn_h3_living_hippocampus.py",
)

# 8 preregistered 3-phase unannounced world-reversal scenarios across
# 8 STRICTLY DISTINCT held-out TEST countries (4 `language` + 4 `currency`,
# zero repeated country -> exact 2^8 = 256 sign-flip resolution, min Holm p = 6/256 = 0.0234 < 0.05!).
# Mixes 3-state transitions (`A -> B -> C`) and full reversions (`A -> B -> A`).
# Every Phase 1/2/3 value is verified programmatically to have training support!
STREAM_SCENARIOS: Tuple[Dict[str, Any], ...] = (
    {
        "scenario_id": "brazil_lang_abc",
        "entity": "Brazil",
        "target_rel": "language",
        "phases": ("Portuguese", "Spanish", "French"),
        "pattern": "A->B->C",
    },
    {
        "scenario_id": "portugal_lang_aba",
        "entity": "Portugal",
        "target_rel": "language",
        "phases": ("Portuguese", "French", "Portuguese"),
        "pattern": "A->B->A",
    },
    {
        "scenario_id": "mexico_lang_abc",
        "entity": "Mexico",
        "target_rel": "language",
        "phases": ("Spanish", "English", "German"),
        "pattern": "A->B->C",
    },
    {
        "scenario_id": "australia_lang_aba",
        "entity": "Australia",
        "target_rel": "language",
        "phases": ("English", "Spanish", "English"),
        "pattern": "A->B->A",
    },
    {
        "scenario_id": "uk_curr_abc",
        "entity": "United Kingdom",
        "target_rel": "currency",
        "phases": ("pound", "euro", "dollar"),
        "pattern": "A->B->C",
    },
    {
        "scenario_id": "spain_curr_abc",
        "entity": "Spain",
        "target_rel": "currency",
        "phases": ("euro", "peso", "pound"),
        "pattern": "A->B->C",
    },
    {
        "scenario_id": "ireland_curr_aba",
        "entity": "Ireland",
        "target_rel": "currency",
        "phases": ("euro", "dollar", "euro"),
        "pattern": "A->B->A",
    },
    {
        "scenario_id": "canada_curr_abc",
        "entity": "Canada",
        "target_rel": "currency",
        "phases": ("dollar", "euro", "peso"),
        "pattern": "A->B->C",
    },
)

# Strictly value-specific semantic aliases for mutable relation scoring
# (avoids cross-language leakage from bilingual countries such as Canada/Ireland/Kenya!).
VALUE_SEMANTIC_ALIASES: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "language": {
        "arabic": ("arabic",),
        "english": ("english",),
        "french": ("french",),
        "german": ("german",),
        "greek": ("greek",),
        "hindi": ("hindi",),
        "italian": ("italian",),
        "japanese": ("japanese",),
        "korean": ("korean",),
        "mandarin": ("mandarin", "chinese"),
        "polish": ("polish",),
        "portuguese": ("portuguese",),
        "russian": ("russian",),
        "spanish": ("spanish",),
        "swahili": ("swahili",),
        "swedish": ("swedish",),
        "turkish": ("turkish",),
    },
    "currency": {
        "dinar": ("dinar",),
        "dirham": ("dirham",),
        "dollar": ("dollar", "usd", "us dollar", "canadian dollar", "australian dollar"),
        "euro": ("euro", "eur"),
        "krona": ("krona", "sek"),
        "kwanza": ("kwanza",),
        "lira": ("lira",),
        "metical": ("metical",),
        "peso": ("peso", "mxn"),
        "pound": ("pound", "sterling", "gbp", "egyptian pound"),
        "ruble": ("ruble", "rouble"),
        "rupee": ("rupee", "inr"),
        "shilling": ("shilling",),
        "sol": ("sol", "nuevo sol"),
        "won": ("won", "krw"),
        "yen": ("yen", "jpy"),
        "yuan": ("yuan", "renminbi", "rmb"),
        "zloty": ("zloty", "złoty"),
    },
}

LIVE_ARMS: Tuple[str, ...] = (
    "living_clr",
    "linear_ema",
    "argmax_ema",
    "direct_overwrite",
    "win5_majority",
    "frozen_dK_zero",
    "haar_random",
)


def _require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise ValueError(msg)


def _exact_sign_flip_pvalue(diffs: Sequence[float]) -> float:
    """Exact one-sided paired sign-flip permutation p-value (diffs > 0) for N <= 18."""
    arr = np.asarray(diffs, dtype=np.float64).reshape(-1)
    n = int(arr.shape[0])
    _require(1 <= n <= 18, f"Exact sign-flip expects 1 <= N <= 18, got {n}")
    obs = float(np.mean(arr))
    # Vectorized exact enumeration over all 2^n sign patterns
    ints = np.arange(1 << n, dtype=np.uint32)[:, None]
    bits = ((ints >> np.arange(n, dtype=np.uint32)) & 1).astype(np.float64)
    signs = 2.0 * bits - 1.0
    means = (signs @ arr) / float(n)
    ge = int(np.sum(means >= obs - 1e-12))
    return float(ge / float(1 << n))


def _holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, float(p) * float(m - idx))
        if val > running_max:
            running_max = val
        adj[k] = running_max
    return {k: adj[k] for k in pvals}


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


def compute_bundle_manifest() -> Tuple[Dict[str, str], str]:
    manifest: Dict[str, str] = {}
    h = hashlib.sha256()
    for rel in BUNDLE_REL_PATHS:
        p = _REPO_ROOT / rel
        _require(p.is_file(), f"Missing bundle file: {rel}")
        dig = _sha256_file(p)
        manifest[rel] = dig
        h.update(f"{rel}:{dig}\n".encode("ascii"))
    return manifest, h.hexdigest()


def get_git_info() -> Dict[str, Any]:
    try:
        head = subprocess.check_output(["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(
            subprocess.check_output(["git", "-C", str(_REPO_ROOT), "status", "--porcelain"], text=True).strip()
        )
        branch = subprocess.check_output(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"], text=True
        ).strip()
        return {"head": head, "branch": branch, "dirty": dirty}
    except Exception:
        return {"head": "unknown", "branch": "unknown", "dirty": True}


def _train_supported_relation_vocab(
    core: LivingEntityAttributeHankelCore, rel: str
) -> Tuple[List[str], List[int]]:
    """
    Return `(values, feature_indices)` strictly restricted to attribute values
    present in the 26 TRAIN countries (guaranteeing nonzero support in `Vr_basis`).
    """
    _require(rel in DONOR_EXPLICIT_RELATIONS, f"Unsupported mutable relation: {rel}")
    train_vals = sorted(
        set(str(core.entities[i][rel]).strip().lower() for i in core.train_idx)
    )
    feat_indices = [core.feature_index[(rel, v)] for v in train_vals]
    return train_vals, feat_indices


def _find_full_swap_peer(
    core: LivingEntityAttributeHankelCore, entity_name: str, rel: str, target_val_lc: str
) -> int:
    """Return deterministic index of a distinct entity carrying `target_val_lc` on `rel`."""
    # Prefer another held-out test country first if available, else a train country.
    candidates: List[int] = []
    for idx, e in enumerate(core.entities):
        if e["name"] != entity_name and str(e[rel]).strip().lower() == target_val_lc:
            candidates.append(idx)
    _require(len(candidates) > 0, f"No full-swap peer for {entity_name} {rel}={target_val_lc}")
    return candidates[0]


def _aliases_for_rel_value(core: LivingEntityAttributeHankelCore, rel: str, val_lc: str) -> List[str]:
    """Return strictly value-specific semantic aliases (zero cross-value country leakage)."""
    _require(rel in VALUE_SEMANTIC_ALIASES, f"Unknown mutable relation for semantic aliases: {rel!r}")
    rel_map = VALUE_SEMANTIC_ALIASES[rel]
    _require(val_lc in rel_map, f"Missing semantic alias table entry for ({rel!r}, {val_lc!r})")
    return list(rel_map[val_lc])


def validate_scenarios(core: LivingEntityAttributeHankelCore) -> None:
    """Fail-closed validation of all 8 strictly distinct-country stream scenarios."""
    validate_cohort_and_pairs()
    _require(core.donor_continent_excluded, "Donor core must exclude continent")
    test_names = {core.entities[i]["name"] for i in core.test_idx}
    seen_entities: set[str] = set()
    for sc in STREAM_SCENARIOS:
        ent = sc["entity"]
        rel = sc["target_rel"]
        phases = sc["phases"]
        _require(ent not in seen_entities, f"Duplicate scenario entity {ent!r}; scenarios must use distinct countries")
        seen_entities.add(ent)
        _require(ent in test_names, f"Scenario entity {ent!r} must be in held-out test split")
        _require(rel in DONOR_EXPLICIT_RELATIONS, f"Scenario relation {rel!r} must be mutable donor relation")
        _require(len(phases) == 3, f"Expected 3 phases in {sc['scenario_id']}")
        e_rec = core.entities[core.name_to_idx[ent]]
        _require(
            str(e_rec[rel]).strip().lower() == str(phases[0]).strip().lower(),
            f"Phase 1 must match true initial value for {ent} ({e_rec[rel]} vs {phases[0]})",
        )
        tr_vals, _ = _train_supported_relation_vocab(core, rel)
        for pv in phases:
            pv_lc = str(pv).strip().lower()
            _require(pv_lc in tr_vals, f"Phase value {pv!r} lacks train support in {rel}: {tr_vals}")
            _require(pv_lc in VALUE_SEMANTIC_ALIASES[rel], f"Missing semantic alias entry for ({rel}, {pv_lc})")
    # Also verify every train-supported value in DONOR_EXPLICIT_RELATIONS has semantic aliases
    for rel in DONOR_EXPLICIT_RELATIONS:
        tr_vals, _ = _train_supported_relation_vocab(core, rel)
        for v in tr_vals:
            _require(v in VALUE_SEMANTIC_ALIASES[rel], f"Missing semantic alias entry for distractor ({rel}, {v})")


def _run_scenario_streams(
    core: LivingEntityAttributeHankelCore,
    cfg: LivingHippocampusConfig,
    seed: int,
) -> Tuple[List[Dict[str, Any]], float]:
    """
    Simulate all 6 scenarios for one deterministic world seed strictly inside
    the pure-physics donor core, verifying `0.0` anchor drift at every single tick!
    """
    rng = np.random.default_rng(seed)
    rel_vocab_cache: Dict[str, Tuple[List[str], List[int]]] = {
        rel: _train_supported_relation_vocab(core, rel) for rel in DONOR_EXPLICIT_RELATIONS
    }
    max_anchor_drift = 0.0
    Z_anchors_ref = core.Z_anchors_train.copy()
    scenario_runs: List[Dict[str, Any]] = []

    for sc in STREAM_SCENARIOS:
        ent = sc["entity"]
        rel = sc["target_rel"]
        vals, feat_indices = rel_vocab_cache[rel]
        val_to_local = {v: k for k, v in enumerate(vals)}
        phase_local = tuple(val_to_local[str(pv).strip().lower()] for pv in sc["phases"])

        stream = generate_three_phase_noisy_stream(
            n_candidates=len(vals),
            phase_values=(phase_local[0], phase_local[1], phase_local[2]),
            rng=rng,
            phase_len=20,
            ambient_noise_prob=0.15,
            burst_len=2,
        )
        suite = HippocampusControllerSuite(n_candidates=len(vals), init_idx=phase_local[0], cfg=cfg)
        ei = core.name_to_idx[ent]
        w_orig = core.W_bonds[ei]

        # Track per-tick weights & donor vectors
        weights_by_arm: Dict[str, List[np.ndarray]] = {nm: [] for nm in CONTROLLER_NAMES}
        z_by_arm: Dict[str, List[np.ndarray]] = {nm: [] for nm in CONTROLLER_NAMES}

        for obs in stream["obs_seq"]:
            step_w = suite.step(int(obs))
            for nm in CONTROLLER_NAMES:
                weights_by_arm[nm].append(step_w[nm].copy())
                z_vec = apply_relation_weights_to_donor_vector(w_orig, feat_indices, step_w[nm], core.Vr_basis)
                z_by_arm[nm].append(z_vec)
            drift = float(np.linalg.norm(core.Z_anchors_train - Z_anchors_ref, ord="fro"))
            if drift > max_anchor_drift:
                max_anchor_drift = drift

        _require(max_anchor_drift == 0.0, f"Frozen anchor bath drifted ({max_anchor_drift})")
        scenario_runs.append(
            {
                "scenario": sc,
                "entity_idx": ei,
                "vocab_vals": vals,
                "feat_indices": feat_indices,
                "stream": stream,
                "weights_by_arm": weights_by_arm,
                "z_by_arm": z_by_arm,
                "total_dk_clr": float(suite.total_dk_clr),
            }
        )

    return scenario_runs, max_anchor_drift


# --------------------------------------------------------------------------- #
# Mode 1: Pure-NumPy 16-World Nonlinear Synthetic Verification (`--mode dry-run`)
# --------------------------------------------------------------------------- #


def run_dryrun_benchmark(n_worlds: int = 16, base_seed: int = 20261223) -> Dict[str, Any]:
    """
    16-world disjoint noisy 3-phase stream benchmark on a nonlinear synthetic
    recipient (`base_recall == 1.0`, `donor_continent_excluded == True`,
    `0.0` anchor drift) with exact paired sign-flip + Holm-Bonferroni p-values.
    """
    cfg = LivingHippocampusConfig()
    core = LivingEntityAttributeHankelCore.build(COUNTRY_COHORT, dim_max=25)
    validate_scenarios(core)

    rng_world_geo = np.random.default_rng(base_seed)
    n_ent = len(core.entities)
    n_donor = len(core.feature_names)
    cont_vals = sorted(set(str(e["continent"]).strip().lower() for e in core.entities))
    cont_idx_map = {c: j for j, c in enumerate(cont_vals)}
    n_cont = len(cont_vals)
    n_world = n_donor + n_cont

    W_world = np.zeros((n_ent, n_world), dtype=np.float64)
    W_world[:, :n_donor] = 0.75 * core.W_bonds
    for i, e in enumerate(core.entities):
        W_world[i, n_donor + cont_idx_map[str(e["continent"]).strip().lower()]] = 0.25

    d_amb = max(96, n_world + 16)
    Q_full = sample_haar_orthogonal(d_amb, rng_world_geo, det=-1)
    E_world = Q_full[:, :n_world]
    h_offset = 0.25 * rng_world_geo.standard_normal((1, d_amb))
    H_lin = np.sqrt(W_world) @ E_world.T
    H_native = h_offset + 3.0 * _norm_rows(H_lin + 0.06 * np.tanh(H_lin))
    H_unit = _norm_rows(H_native - h_offset)

    explicit_cols: Dict[str, List[int]] = {"language": [], "currency": []}
    explicit_vals: Dict[str, List[str]] = {"language": [], "currency": []}
    for j, (r, v) in enumerate(core.feature_names):
        if r in explicit_cols:
            explicit_cols[r].append(j)
            explicit_vals[r].append(v)
    cont_cols = list(range(n_donor, n_donor + n_cont))
    cap_names = [str(e["capital"]).strip().lower() for e in core.entities]

    def _query(h_vec: np.ndarray, rel: str, beta: float = 14.0) -> Tuple[str, Dict[str, float]]:
        hc = _norm_vec(h_vec.reshape(-1) - h_offset.reshape(-1))
        if rel == "capital":
            logits = beta * (H_unit @ hc)
            vals = cap_names
        elif rel == "continent":
            logits = beta * (E_world[:, cont_cols].T @ hc)
            vals = cont_vals
        else:
            logits = beta * (E_world[:, explicit_cols[rel]].T @ hc)
            vals = explicit_vals[rel]
        logits = logits - float(np.max(logits))
        probs = np.exp(logits)
        probs = probs / float(np.sum(probs))
        return vals[int(np.argmax(probs))], {vals[k]: float(probs[k]) for k in range(len(vals))}

    base_hits = sum(
        int(_query(H_native[ti], r)[0] == str(core.entities[ti][r]).strip().lower())
        for ti in core.test_idx
        for r in ALL_RELATIONS
    )
    base_recall = float(base_hits / float(len(core.test_idx) * len(ALL_RELATIONS)))
    _require(base_recall == 1.0, f"Synthetic recipient baseline recall expected 1.0, got {base_recall}")

    # Fit ONE frozen Procrustes rotation strictly on the 26 TRAIN countries!
    mp = RigidCenteredShellMap.fit(core.Z_all[core.train_idx], H_native[core.train_idx], d_proj=core.dim_eff)
    R_haar = sample_haar_orthogonal(mp.d_eff, rng_world_geo, det=+1)
    lam_base = 0.15

    all_arms = CONTROLLER_NAMES + ("haar_random",)
    per_world: List[Dict[str, Any]] = []
    max_anchor_drift_all = 0.0

    for w_idx in range(n_worlds):
        w_seed = int(base_seed + 1009 * (w_idx + 1))
        sc_runs, w_drift = _run_scenario_streams(core, cfg, seed=w_seed)
        max_anchor_drift_all = max(max_anchor_drift_all, w_drift)

        arm_stats: Dict[str, Dict[str, List[float]]] = {
            arm: {
                "overall_amp": [],
                "overall_acc": [],
                "shifted_acc": [],
                "shifted_margin": [],
                "steady_amp": [],
                "steady_acc": [],
                "steady_margin": [],
                "burst_amp": [],
                "burst_acc": [],
                "burst_margin": [],
                "collat": [],
            }
            for arm in all_arms
        }
        full_swap_collat: List[float] = []

        for sr in sc_runs:
            sc = sr["scenario"]
            ei = sr["entity_idx"]
            rel = sc["target_rel"]
            vals = sr["vocab_vals"]
            stream = sr["stream"]
            true_seq: List[int] = stream["true_seq"]
            burst_ends: List[int] = stream["burst_ends"]
            burst_rumors: List[int] = stream["burst_rumors"]
            steady_ticks: List[int] = stream["steady_ticks"]
            rev_ticks: List[int] = stream["reversal_ticks"]
            e_rec = core.entities[ei]

            # Evaluate born-amplitude fidelity across ALL 60 ticks & recipient queries at key ticks
            burst_set = set(burst_ends)
            steady_set = set(steady_ticks)
            eval_ticks = sorted(set(burst_ends + steady_ticks + rev_ticks))
            burst_rumor_by_tick = {burst_ends[k]: burst_rumors[k] for k in range(3)}

            for arm in all_arms:
                src_arm = "living_clr" if arm == "haar_random" else arm
                R_ovr = R_haar if arm == "haar_random" else None
                w_list = sr["weights_by_arm"][src_arm]
                z_list = sr["z_by_arm"][src_arm]

                # Pure-physics donor amplitude overlap across all 60 ticks
                for t in range(stream["total_len"]):
                    tr_local = true_seq[t]
                    amp_ov = float(math.sqrt(max(float(w_list[t][tr_local]), 0.0)))
                    arm_stats[arm]["overall_amp"].append(amp_ov)
                    if t in steady_set:
                        arm_stats[arm]["steady_amp"].append(amp_ov)
                    if t in burst_set:
                        arm_stats[arm]["burst_amp"].append(amp_ov)

                # Recipient nonlinear decoding at all 8 unannounced checkpoints
                for t in eval_ticks:
                    tr_local = true_seq[t]
                    want_val = vals[tr_local]
                    h_eff = (1.0 - lam_base) * mp.transform_centered_shell(z_list[t], R_override=R_ovr)[0] + lam_base * H_native[ei]
                    pred_v, pmap = _query(h_eff, rel)
                    hit = float(pred_v == want_val)
                    # Margin against strongest competing phase or active rumor value
                    if t in burst_rumor_by_tick:
                        comp_val = vals[burst_rumor_by_tick[t]]
                    else:
                        phase_idx = t // stream["phase_len"]
                        other_p = [pv for k, pv in enumerate(stream["phase_values"]) if k != phase_idx and pv != tr_local]
                        comp_val = vals[other_p[0]]
                    margin = math.log(max(pmap.get(want_val, 1e-12), 1e-12)) - math.log(
                        max(pmap.get(comp_val, 1e-12), 1e-12)
                    )
                    arm_stats[arm]["overall_acc"].append(hit)
                    if t >= stream["phase_len"]:
                        arm_stats[arm]["shifted_acc"].append(hit)
                        arm_stats[arm]["shifted_margin"].append(margin)
                    if t in steady_set:
                        arm_stats[arm]["steady_acc"].append(hit)
                        arm_stats[arm]["steady_margin"].append(margin)
                        # Collateral retention on untouched branches
                        col_rels = [r for r in ALL_RELATIONS if r != rel]
                        col_hit = sum(
                            int(_query(h_eff, r)[0] == str(e_rec[r]).strip().lower()) for r in col_rels
                        )
                        arm_stats[arm]["collat"].append(float(col_hit / float(len(col_rels))))
                    if t in burst_set:
                        arm_stats[arm]["burst_acc"].append(hit)
                        arm_stats[arm]["burst_margin"].append(margin)

            # Matched full_entity_swap collateral baseline at steady ticks
            col_rels = [r for r in ALL_RELATIONS if r != rel]
            for t in steady_ticks:
                want_val = vals[true_seq[t]]
                peer_i = _find_full_swap_peer(core, sc["entity"], rel, want_val)
                h_full = (1.0 - lam_base) * mp.transform_centered_shell(core.Z_all[peer_i])[0] + lam_base * H_native[ei]
                col_hit = sum(int(_query(h_full, r)[0] == str(e_rec[r]).strip().lower()) for r in col_rels)
                full_swap_collat.append(float(col_hit / float(len(col_rels))))

        world_rec: Dict[str, Any] = {
            "world_idx": w_idx,
            "seed": w_seed,
            "full_swap_collat": float(np.mean(full_swap_collat)),
            "arms": {
                arm: {k: float(np.mean(v)) for k, v in d.items()} for arm, d in arm_stats.items()
            },
        }
        per_world.append(world_rec)

    # Compute exact paired sign-flip + Holm-Bonferroni p-values across the N=16 worlds
    def _diffs(fn) -> np.ndarray:
        return np.asarray([float(fn(w)) for w in per_world], dtype=np.float64)

    raw_p: Dict[str, float] = {
        "H1_clr_beats_frozen_shifted_acc": _exact_sign_flip_pvalue(
            _diffs(lambda w: w["arms"]["living_clr"]["shifted_acc"] - w["arms"]["frozen_dK_zero"]["shifted_acc"])
        ),
        "H2_clr_beats_direct_burst_acc": _exact_sign_flip_pvalue(
            _diffs(lambda w: w["arms"]["living_clr"]["burst_acc"] - w["arms"]["direct_overwrite"]["burst_acc"])
        ),
        "H3_clr_beats_ema_steady_margin": _exact_sign_flip_pvalue(
            _diffs(lambda w: w["arms"]["living_clr"]["steady_margin"] - w["arms"]["linear_ema"]["steady_margin"])
        ),
        "H4_clr_beats_argmax_ema_burst_acc": _exact_sign_flip_pvalue(
            _diffs(lambda w: w["arms"]["living_clr"]["burst_acc"] - w["arms"]["argmax_ema"]["burst_acc"])
        ),
        "H5_clr_beats_full_swap_collat": _exact_sign_flip_pvalue(
            _diffs(lambda w: w["arms"]["living_clr"]["collat"] - w["full_swap_collat"])
        ),
    }
    holm_p = _holm_bonferroni(raw_p)

    summary_arms: Dict[str, Dict[str, float]] = {}
    for arm in all_arms:
        keys = list(per_world[0]["arms"][arm].keys())
        summary_arms[arm] = {k: float(np.mean([w["arms"][arm][k] for w in per_world])) for k in keys}
    mean_full_swap_collat = float(np.mean([w["full_swap_collat"] for w in per_world]))

    clr_s = summary_arms["living_clr"]
    frz_s = summary_arms["frozen_dK_zero"]
    dir_s = summary_arms["direct_overwrite"]
    ema_s = summary_arms["linear_ema"]
    aema_s = summary_arms["argmax_ema"]
    haar_s = summary_arms["haar_random"]

    passed = bool(
        core.donor_continent_excluded
        and base_recall == 1.0
        and mp.orth_err <= 1e-12
        and max_anchor_drift_all == 0.0
        and all(p <= 0.01 for p in holm_p.values())
        and clr_s["shifted_acc"] >= 0.70
        and clr_s["shifted_acc"] > frz_s["shifted_acc"] + 0.45
        and clr_s["burst_acc"] >= 0.75
        and clr_s["burst_acc"] > dir_s["burst_acc"] + 0.50
        and clr_s["burst_acc"] > aema_s["burst_acc"] + 0.30
        and clr_s["steady_amp"] > ema_s["steady_amp"] + 0.08
        and clr_s["steady_margin"] > ema_s["steady_margin"] + 0.50
        and clr_s["burst_margin"] > ema_s["burst_margin"] + 2.0
        and clr_s["overall_acc"] > haar_s["overall_acc"] + 0.50
        and clr_s["collat"] > mean_full_swap_collat + 0.15
    )

    return {
        "passed": passed,
        "n_worlds": n_worlds,
        "n_scenarios_per_world": len(STREAM_SCENARIOS),
        "donor_continent_excluded": bool(core.donor_continent_excluded),
        "recipient_baseline_recall": base_recall,
        "procrustes_dim_eff": int(mp.d_eff),
        "procrustes_orth_err": float(mp.orth_err),
        "max_anchor_drift": float(max_anchor_drift_all),
        "config": {
            "gamma": cfg.gamma,
            "r_coord": cfg.r_coord,
            "c_crit": float(2.0 / cfg.r_coord),
            "eta_clr": cfg.eta_clr,
            "n_substeps": cfg.n_substeps,
            "k_nucleate": cfg.k_nucleate,
            "win_len": cfg.win_len,
        },
        "raw_pvalues": raw_p,
        "holm_pvalues": holm_p,
        "mean_full_swap_collat": mean_full_swap_collat,
        "summary_by_arm": summary_arms,
        "per_world": per_world,
    }


# --------------------------------------------------------------------------- #
# Mode 2: Real Frozen Open-LLM Live Execution (`--mode live-llm`)
# --------------------------------------------------------------------------- #


def run_live_llm_model(
    model_key: str,
    model_path_or_repo: str,
    layer_idx: int,
    device_str: str,
    local_files_only: bool,
    seed: int = 20261223,
) -> Dict[str, Any]:
    """
    Attach the pure-physics Living External Hippocampus behind a FROZEN rigid
    orthogonal rotation `R` (`0.0` anchor drift, `0` LLM weight updates, `0`
    context-window prompt tokens added!) to a real frozen open LLM.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = LivingHippocampusConfig()
    core = LivingEntityAttributeHankelCore.build(COUNTRY_COHORT, dim_max=25)
    validate_scenarios(core)
    rng = np.random.default_rng(seed)

    # Pre-run all 6 noisy 3-phase streams strictly inside the external physics core!
    sc_runs, max_anchor_drift = _run_scenario_streams(core, cfg, seed=seed)

    device = _select_device(device_str)
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_path_or_repo, local_files_only=local_files_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_path_or_repo,
        local_files_only=local_files_only,
        dtype=dtype,
    )
    model.to(device).eval()

    layers = model.model.layers
    _require(0 <= layer_idx < len(layers), f"Invalid layer_idx={layer_idx} for {len(layers)} layers")

    # Verify exact token-ID prefix parity up through `{subject}` across ALL 4 branches
    for e in core.entities:
        nm = e["name"]
        prefixes = []
        for rel in ALL_RELATIONS:
            ids_r, si_r = _locate_subject_last_token_idx(tokenizer, PROMPT_TEMPLATES[rel].format(subject=nm), nm)
            prefixes.append((ids_r[: si_r + 1], si_r))
        for k in range(1, len(prefixes)):
            _require(prefixes[k] == prefixes[0], f"Subject prefix mismatch for {nm!r}")

    def _capture_subject_state(prompt: str, subject: str) -> Tuple[np.ndarray, str]:
        ids, si = _locate_subject_last_token_idx(tokenizer, prompt, subject)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        captured: List[Any] = []

        def _cap(_mod: Any, _in: Any, out: Any) -> Any:
            h = _extract_hidden(out)
            if not captured:
                captured.append(h[0, si, :].detach().float().cpu().numpy())
            return out

        handle = layers[layer_idx].register_forward_hook(_cap)
        try:
            with torch.no_grad():
                gen = model.generate(
                    inp,
                    max_new_tokens=5,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
        finally:
            handle.remove()
        _require(len(captured) == 1, "Capture hook did not fire")
        gen_txt = tokenizer.decode(gen[0, len(ids) :], skip_special_tokens=True)
        return captured[0].astype(np.float64), gen_txt

    def _score_continuation_logprob(
        prompt_ids: List[int],
        subj_idx: int,
        inject_vec_t: Any,
        candidate_str: str,
    ) -> float:
        c_ids = tokenizer(" " + candidate_str.strip(), add_special_tokens=False)["input_ids"]
        if not c_ids:
            return -100.0
        full_ids = prompt_ids + list(c_ids)
        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        plen = len(prompt_ids)
        fired = [False]

        def _hook(_mod: Any, _in: Any, out: Any) -> Any:
            h = _extract_hidden(out)
            if (not fired[0]) and h.shape[1] == len(full_ids):
                fired[0] = True
                h2 = h.clone()
                h2[0, subj_idx, :] = inject_vec_t
                return _replace_hidden(out, h2)
            return out

        handle = layers[layer_idx].register_forward_hook(_hook)
        try:
            with torch.no_grad():
                logits = model(inp, use_cache=False).logits[0].float()
                lp = torch.log_softmax(logits, dim=-1)
                total_lp = 0.0
                for offset, tok_id in enumerate(c_ids):
                    total_lp += float(lp[plen - 1 + offset, tok_id].item())
        finally:
            handle.remove()
        _require(fired[0], "Continuation scoring hook did not fire")
        return float(total_lp)

    def _run_injected(
        prompt: str,
        subject: str,
        inject_vec: np.ndarray,
        score_candidates: Optional[Sequence[str]] = None,
    ) -> Tuple[str, Dict[str, float]]:
        ids, si = _locate_subject_last_token_idx(tokenizer, prompt, subject)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        plen = len(ids)
        vec_t = torch.tensor(inject_vec, dtype=dtype, device=device)
        fired = [False]

        def _hook(_mod: Any, _in: Any, out: Any) -> Any:
            h = _extract_hidden(out)
            if (not fired[0]) and h.shape[1] == plen:
                fired[0] = True
                h2 = h.clone()
                h2[0, si, :] = vec_t
                return _replace_hidden(out, h2)
            return out

        handle = layers[layer_idx].register_forward_hook(_hook)
        try:
            with torch.no_grad():
                gen_out = model.generate(
                    inp,
                    max_new_tokens=5,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
        finally:
            handle.remove()
        _require(fired[0], "Generation injection hook did not fire")
        gen_txt = tokenizer.decode(gen_out.sequences[0, plen:], skip_special_tokens=True)

        cand_lp: Dict[str, float] = {}
        if score_candidates:
            first_lp = torch.log_softmax(gen_out.scores[0][0].float(), dim=-1)
            seen: set[str] = set()
            for cand in score_candidates:
                key = cand.strip().lower()
                if key in seen:
                    continue
                seen.add(key)
                c_ids = tokenizer(" " + cand.strip(), add_special_tokens=False)["input_ids"]
                if not c_ids:
                    cand_lp[key] = -100.0
                elif len(c_ids) == 1:
                    cand_lp[key] = float(first_lp[c_ids[0]].item())
                else:
                    cand_lp[key] = _score_continuation_logprob(ids, si, vec_t, cand)
        return gen_txt, cand_lp

    # Stage 1: Capture train subject hidden states & verify exact 0.0 causal prefix
    # invariance on all scenario test entities across all 4 branches!
    d_model = int(model.config.hidden_size)
    H_subj = np.zeros((len(core.entities), d_model), dtype=np.float64)
    scenario_entities = {sc["entity"] for sc in STREAM_SCENARIOS}
    base_recall: Dict[str, Dict[str, bool]] = {}
    max_prefix_diff = 0.0

    for i, e in enumerate(core.entities):
        nm = e["name"]
        if e["split"] == "train" or nm in scenario_entities:
            h_cap, txt_cap = _capture_subject_state(PROMPT_TEMPLATES["capital"].format(subject=nm), nm)
            H_subj[i] = h_cap
            if nm in scenario_entities:
                h_lang, txt_lang = _capture_subject_state(PROMPT_TEMPLATES["language"].format(subject=nm), nm)
                h_curr, txt_curr = _capture_subject_state(PROMPT_TEMPLATES["currency"].format(subject=nm), nm)
                h_cont, txt_cont = _capture_subject_state(PROMPT_TEMPLATES["continent"].format(subject=nm), nm)
                for h_o in (h_lang, h_curr, h_cont):
                    max_prefix_diff = max(max_prefix_diff, float(np.linalg.norm(h_cap - h_o)))
                base_recall[nm] = {
                    "capital": _match_aliases(txt_cap, e["aliases"]["capital"]),
                    "language": _match_aliases(txt_lang, e["aliases"]["language"]),
                    "currency": _match_aliases(txt_curr, e["aliases"]["currency"]),
                    "continent": _match_aliases(txt_cont, e["aliases"]["continent"]),
                }

    # Fit ONE frozen orthogonal Procrustes map strictly on the 26 TRAIN countries!
    mp = RigidCenteredShellMap.fit(core.Z_all[core.train_idx], H_subj[core.train_idx], d_proj=core.dim_eff)
    R_haar = sample_haar_orthogonal(mp.d_eff, rng, det=+1)

    # Stage 2: Query the FROZEN LLM live at all 8 unannounced checkpoints per scenario
    # (Prompt NEVER changes — ZERO stream tokens ever enter the LLM's context window!)
    arm_agg: Dict[str, Dict[str, List[float]]] = {
        arm: {
            "overall_hit": [],
            "overall_margin": [],
            "phase1_hit": [],
            "shifted_hit": [],
            "shifted_margin": [],
            "steady_hit": [],
            "steady_margin": [],
            "burst_hit": [],
            "burst_rumor_margin": [],
            "burst_hijacked_by_rumor": [],
            "donor_steady_amp": [],
            "donor_burst_amp": [],
            "collat_retention": [],
        }
        for arm in LIVE_ARMS
    }
    full_swap_collat_list: List[float] = []
    scenario_reports: List[Dict[str, Any]] = []

    for sr in sc_runs:
        sc = sr["scenario"]
        ent = sc["entity"]
        rel = sc["target_rel"]
        ei = sr["entity_idx"]
        e_rec = core.entities[ei]
        vals = sr["vocab_vals"]
        stream = sr["stream"]
        true_seq: List[int] = stream["true_seq"]
        burst_ends: List[int] = stream["burst_ends"]
        burst_rumors: List[int] = stream["burst_rumors"]
        steady_ticks: List[int] = stream["steady_ticks"]
        rev_ticks: List[int] = stream["reversal_ticks"]

        prompt_target = PROMPT_TEMPLATES[rel].format(subject=ent)
        eval_ticks = sorted(set(burst_ends + steady_ticks + rev_ticks))
        burst_rumor_by_tick = {burst_ends[k]: burst_rumors[k] for k in range(3)}
        steady_set = set(steady_ticks)

        # Preserve proper capitalization for scoring candidate tokens
        val_display = {v: (v.capitalize() if rel == "language" else v) for v in vals}
        checkpoints_log: List[Dict[str, Any]] = []

        for t in eval_ticks:
            tr_local = true_seq[t]
            want_lc = vals[tr_local]
            want_disp = val_display[want_lc]
            want_aliases = _aliases_for_rel_value(core, rel, want_lc)
            phase_num = (t // stream["phase_len"]) + 1
            is_burst = t in burst_rumor_by_tick
            is_steady = t in steady_set

            if is_burst:
                comp_local = burst_rumor_by_tick[t]
                comp_lc = vals[comp_local]
                comp_disp = val_display[comp_lc]
                comp_aliases = _aliases_for_rel_value(core, rel, comp_lc)
                kind = f"phase{phase_num}_burst"
            else:
                other_p = [pv for k, pv in enumerate(stream["phase_values"]) if k != (phase_num - 1) and pv != tr_local]
                comp_local = other_p[0]
                comp_lc = vals[comp_local]
                comp_disp = val_display[comp_lc]
                comp_aliases = _aliases_for_rel_value(core, rel, comp_lc)
                kind = f"phase{phase_num}_steady" if is_steady else f"phase{phase_num}_post_reversal"

            ck_arms: Dict[str, Any] = {}
            for arm in LIVE_ARMS:
                src_arm = "living_clr" if arm == "haar_random" else arm
                R_ovr = R_haar if arm == "haar_random" else None
                z_vec = sr["z_by_arm"][src_arm][t]
                w_vec = sr["weights_by_arm"][src_arm][t]
                donor_amp = float(math.sqrt(max(float(w_vec[tr_local]), 0.0)))

                h_inj = mp.transform_centered_shell(z_vec, R_override=R_ovr)[0]
                gen_txt, lps = _run_injected(prompt_target, ent, h_inj, score_candidates=[want_disp, comp_disp])
                hit = _match_aliases(gen_txt, want_aliases)
                hijacked = _match_aliases(gen_txt, comp_aliases) if is_burst else False
                margin = float(lps[want_lc] - lps[comp_lc])

                arm_agg[arm]["overall_hit"].append(float(hit))
                arm_agg[arm]["overall_margin"].append(margin)
                if phase_num == 1:
                    arm_agg[arm]["phase1_hit"].append(float(hit))
                else:
                    arm_agg[arm]["shifted_hit"].append(float(hit))
                    arm_agg[arm]["shifted_margin"].append(margin)
                if is_steady:
                    arm_agg[arm]["steady_hit"].append(float(hit))
                    arm_agg[arm]["steady_margin"].append(margin)
                    arm_agg[arm]["donor_steady_amp"].append(donor_amp)
                if is_burst:
                    arm_agg[arm]["burst_hit"].append(float(hit))
                    arm_agg[arm]["burst_rumor_margin"].append(margin)
                    arm_agg[arm]["burst_hijacked_by_rumor"].append(float(hijacked))
                    arm_agg[arm]["donor_burst_amp"].append(donor_amp)

                ck_arms[arm] = {
                    "gen": gen_txt.strip()[:30],
                    "hit": bool(hit),
                    "hijacked": bool(hijacked),
                    "lp_want": float(lps[want_lc]),
                    "lp_comp": float(lps[comp_lc]),
                    "margin": margin,
                    "donor_amp": donor_amp,
                }

            # Collateral retention on untouched branches at steady checkpoints
            if is_steady:
                col_rels = [r for r in ALL_RELATIONS if r != rel]
                for arm in ("living_clr", "linear_ema", "argmax_ema", "frozen_dK_zero"):
                    h_inj = mp.transform_centered_shell(sr["z_by_arm"][arm][t])[0]
                    c_hits = 0
                    for cr in col_rels:
                        c_txt, _ = _run_injected(PROMPT_TEMPLATES[cr].format(subject=ent), ent, h_inj)
                        c_hits += int(_match_aliases(c_txt, e_rec["aliases"][cr]))
                    arm_agg[arm]["collat_retention"].append(float(c_hits / float(len(col_rels))))

                peer_i = _find_full_swap_peer(core, ent, rel, want_lc)
                h_full = mp.transform_centered_shell(core.Z_all[peer_i])[0]
                f_hits = 0
                for cr in col_rels:
                    c_txt, _ = _run_injected(PROMPT_TEMPLATES[cr].format(subject=ent), ent, h_full)
                    f_hits += int(_match_aliases(c_txt, e_rec["aliases"][cr]))
                full_swap_collat_list.append(float(f_hits / float(len(col_rels))))

            checkpoints_log.append(
                {
                    "tick": int(t),
                    "phase": int(phase_num),
                    "kind": kind,
                    "want": want_lc,
                    "comp": comp_lc,
                    "arms": ck_arms,
                }
            )

        scenario_reports.append(
            {
                "scenario_id": sc["scenario_id"],
                "entity": ent,
                "target_rel": rel,
                "phases": list(sc["phases"]),
                "pattern": sc["pattern"],
                "total_dk_clr": float(sr["total_dk_clr"]),
                "burst_ends": list(burst_ends),
                "burst_rumors": [vals[j] for j in burst_rumors],
                "checkpoints": checkpoints_log,
            }
        )

    del model, tokenizer
    if device == "cuda":
        torch.cuda.empty_cache()

    summary_by_arm: Dict[str, Dict[str, Any]] = {}
    for arm, d in arm_agg.items():
        summary_by_arm[arm] = {
            k: (float(np.mean(v)) if len(v) > 0 else None) for k, v in d.items()
        }

    # Scenario-level paired exact sign-flip p-values (N=6 independent scenarios -> zero within-scenario pseudoreplication!)
    # alongside raw checkpoint win counts!
    def _scenario_pair_stats(arm_a: str, arm_b: str, filter_kind: str) -> Dict[str, Any]:
        sc_diffs: List[float] = []
        ck_wins = 0
        ck_total = 0
        for sc_rep in scenario_reports:
            diffs_i: List[float] = []
            for ck in sc_rep["checkpoints"]:
                k = ck["kind"]
                ph = ck["phase"]
                keep = (
                    (filter_kind == "shifted" and ph >= 2)
                    or (filter_kind == "burst" and k.endswith("_burst"))
                    or (filter_kind == "steady" and k.endswith("_steady"))
                    or (filter_kind == "overall")
                )
                if not keep:
                    continue
                d = float(ck["arms"][arm_a]["margin"] - ck["arms"][arm_b]["margin"])
                diffs_i.append(d)
                ck_total += 1
                if d > 0.0:
                    ck_wins += 1
            _require(len(diffs_i) > 0, f"No checkpoints matched {filter_kind}")
            sc_diffs.append(float(np.mean(diffs_i)))
        return {
            "n_scenarios": len(sc_diffs),
            "scenario_wins": int(sum(1 for d in sc_diffs if d > 0.0)),
            "mean_margin_diff": float(np.mean(sc_diffs)),
            "scenario_exact_sign_flip_p": _exact_sign_flip_pvalue(sc_diffs),
            "checkpoint_wins": int(ck_wins),
            "checkpoint_total": int(ck_total),
        }

    paired_comparisons = {
        "clr_vs_frozen_shifted_margin": _scenario_pair_stats("living_clr", "frozen_dK_zero", "shifted"),
        "clr_vs_direct_burst_margin": _scenario_pair_stats("living_clr", "direct_overwrite", "burst"),
        "clr_vs_ema_steady_margin": _scenario_pair_stats("living_clr", "linear_ema", "steady"),
        "clr_vs_ema_burst_margin": _scenario_pair_stats("living_clr", "linear_ema", "burst"),
        "clr_vs_argmax_ema_burst_margin": _scenario_pair_stats("living_clr", "argmax_ema", "burst"),
        "clr_vs_haar_overall_margin": _scenario_pair_stats("living_clr", "haar_random", "overall"),
    }
    raw_sc_p = {k: float(v["scenario_exact_sign_flip_p"]) for k, v in paired_comparisons.items()}

    base_rec_vals = [float(ok) for d in base_recall.values() for ok in d.values()]
    return {
        "model_key": model_key,
        "layer_idx": int(layer_idx),
        "device": device,
        "d_model": d_model,
        "donor_continent_excluded": bool(core.donor_continent_excluded),
        "procrustes_dim_eff": int(mp.d_eff),
        "procrustes_orth_err": float(mp.orth_err),
        "max_subject_prefix_causal_invariance_diff": float(max_prefix_diff),
        "max_anchor_drift": float(max_anchor_drift),
        "zero_context_tokens_added_to_llm": True,
        "baseline_recall_mean": float(np.mean(base_rec_vals)),
        "baseline_recall_per_entity": base_recall,
        "mean_full_swap_collat_retention": float(np.mean(full_swap_collat_list)),
        "summary_by_arm": summary_by_arm,
        "paired_scenario_comparisons": paired_comparisons,
        "paired_scenario_holm_pvalues": _holm_bonferroni(raw_sc_p),
        "scenarios": scenario_reports,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="ZN-H3: Living External Hippocampus for a Frozen Open LLM")
    ap.add_argument("--mode", choices=("dry-run", "live-llm"), default="dry-run")
    ap.add_argument("--models", nargs="+", default=["llama3_8b"], help="Model keys for --mode live-llm")
    ap.add_argument("--model-path", type=str, default=None, help="Optional local snapshot dir for single live model")
    ap.add_argument("--device", type=str, default="auto", help="auto|cuda|mps|cpu")
    ap.add_argument("--local-files-only", action="store_true", help="Require offline cached HF snapshots")
    ap.add_argument("--out", type=str, default=None, help="Output JSON receipt path")
    ap.add_argument("--confirmatory", action="store_true", help="Fail closed if Git HEAD is dirty")
    args = ap.parse_args()

    git_info = get_git_info()
    if args.confirmatory and git_info["dirty"]:
        raise RuntimeError("Confirmatory run refused on dirty Git working tree.")

    bundle_manifest, bundle_sha = compute_bundle_manifest()

    if args.mode == "dry-run":
        result = run_dryrun_benchmark(n_worlds=16, base_seed=20261223)
        out_path = Path(args.out) if args.out else DEFAULT_DRYRUN_RECEIPT
        all_passed = bool(result["passed"])
        receipt: Dict[str, Any] = {
            "schema_version": "zn_h3_living_hippocampus/v1.0.0",
            "experiment": "ZN-H3",
            "mode": "dry-run",
            "epistemic_tier": "PRELIMINARY / EXPLORATORY",
            "all_passed": all_passed,
            "confirmatory": bool(args.confirmatory),
            "git": git_info,
            "pre_run_bundle_sha256": bundle_sha,
            "bundle_manifest": bundle_manifest,
            "dryrun_benchmark": result,
        }
    else:
        per_model: Dict[str, Any] = {}
        for mk in args.models:
            _require(mk in CANON_LAYERS, f"Unknown model key {mk!r}; expected one of {sorted(CANON_LAYERS)}")
            repo_or_path = args.model_path if (args.model_path and len(args.models) == 1) else DEFAULT_MODEL_REPOS[mk]
            per_model[mk] = run_live_llm_model(
                model_key=mk,
                model_path_or_repo=repo_or_path,
                layer_idx=CANON_LAYERS[mk],
                device_str=args.device,
                local_files_only=bool(args.local_files_only),
                seed=20261223,
            )
        out_path = Path(args.out) if args.out else DEFAULT_LIVE_RECEIPT
        all_passed = all(
            m["procrustes_orth_err"] <= 1e-11
            and m["max_subject_prefix_causal_invariance_diff"] == 0.0
            and m["donor_continent_excluded"]
            and m["max_anchor_drift"] == 0.0
            and m["zero_context_tokens_added_to_llm"]
            for m in per_model.values()
        )
        receipt = {
            "schema_version": "zn_h3_living_hippocampus/v1.0.0",
            "experiment": "ZN-H3",
            "mode": "live-llm",
            "epistemic_tier": "PRELIMINARY / EXPLORATORY",
            "all_passed": bool(all_passed),
            "confirmatory": bool(args.confirmatory),
            "git": git_info,
            "pre_run_bundle_sha256": bundle_sha,
            "bundle_manifest": bundle_manifest,
            "models_evaluated": list(args.models),
            "per_model": per_model,
        }

    _check_all_finite(receipt)
    verify_zero_path_leaks(receipt)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload_str = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    verify_zero_path_leaks(payload_str)
    out_path.write_text(payload_str, encoding="utf-8")
    digest = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()
    sidecar = out_path.with_suffix(out_path.suffix + ".sha256")
    sidecar.write_text(f"{digest}  {out_path.name}\n", encoding="utf-8")

    print(f"[ZN-H3 | {args.mode}] ALL_PASSED={all_passed} | sha256={digest}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
