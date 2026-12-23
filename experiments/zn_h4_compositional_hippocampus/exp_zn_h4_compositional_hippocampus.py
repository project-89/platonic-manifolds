#!/usr/bin/env python3
"""
Experiment ZN-H4 — Compositional Multi-Fact & Long-Horizon Continual Living
External Hippocampus for Frozen Open Language Models
===========================================================================

Tests two frontier capabilities beyond single-attribute dense streaming (ZN-H3):
  1. Compositional multi-fact steering from ONE single-token injection:
     Both `language` AND `currency` evolve asynchronously across 4 phases
     (`T = 96` global ticks) on 8 strictly distinct held-out test countries
     behind ONE frozen orthogonal Procrustes bridge (`R in O(25)`, `0.0` anchor
     drift, `0` LLM weight updates, `0` context tokens added to the prompt).
     All 24 shifted `(language, currency)` states are programmatically verified
     strictly out-of-distribution (`0/24` matches across all 26 training
     countries), making single-entity lookup (`full_entity_swap`) structurally
     incapable of matching both branches simultaneously.
  2. Long-horizon interleaved silent-gap retention & burst/agility Pareto frontier:
     During Phases 2, 3, and 4 (`24` global ticks each), the active attribute
     undergoes an unannounced shift with `15%` ambient noise plus a randomized
     **3-tick** coherent false-rumor burst while the other attribute stays
     **silent for all 24 global ticks**. We compare ring-buffer-free local
     `living_clr` (`(c, k)` scalar state per bond) synchronously against:
       - `global_win11_majority`   (shared 11-tick ring buffer -> evicted across 24-tick silent gaps)
       - `per_attr_win5_majority`  (per-attribute 5-tick ring buffer -> hijacked by 3-tick bursts)
       - `per_attr_win11_majority` (per-attribute 11-tick ring buffer -> lags at early reversal +5)
       - `per_attr_win9_majority`  (candid high-memory per-attribute 9-tick ring buffer control)
       - `linear_ema` & `argmax_ema` (fed the IDENTICAL per-relation `c(t)`)
       - `direct_overwrite`, `frozen_dK_zero`, `haar_random`, and `full_entity_swap`.

Modes:
  --mode dry-run   : Deterministic pure-NumPy 16-world nonlinear synthetic
                     recipient benchmark (`-IB == -IBO` exact 0-byte parity).
  --mode live-llm  : Runs live on frozen open LLMs (e.g. `Meta-Llama-3.1-8B` L7
                     and `Qwen/Qwen2.5-7B` L8 on Apple MPS / CUDA) using exact
                     multi-token continuation log-probabilities and strictly
                     value-specific semantic aliases.

Runtime Purity:
  - ZERO bare `assert` statements (`-IB == -IBO` parity), ZERO `scipy`/`sklearn`,
    ZERO workstation path leaks.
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
from experiments.zn_h3_living_hippocampus.exp_zn_h3_living_hippocampus import (
    VALUE_SEMANTIC_ALIASES,
    _aliases_for_rel_value,
    _check_all_finite,
    _exact_sign_flip_pvalue,
    _holm_bonferroni,
    _train_supported_relation_vocab,
)
from zero_nn.compositional_hippocampus import (
    COMPOSITIONAL_CONTROLLER_NAMES,
    CompositionalControllerSuite,
    CompositionalHippocampusConfig,
    apply_multi_relation_weights_to_donor_vector,
    generate_compositional_four_phase_stream,
)
from zero_nn.hankel_realization import sample_haar_orthogonal
from zero_nn.path_hygiene import verify_zero_path_leaks

DEFAULT_DRYRUN_RECEIPT = _EXP_DIR / "receipts" / "zn_h4_dryrun_receipt.json"
DEFAULT_LIVE_RECEIPT = _EXP_DIR / "receipts" / "zn_h4_live_llm_receipt.json"

MUTABLE_RELATIONS: Tuple[str, str] = ("language", "currency")

BUNDLE_REL_PATHS: Tuple[str, ...] = (
    "zero_nn/hankel_realization.py",
    "zero_nn/compositional_hippocampus.py",
    "experiments/zn_h2_multibranch_steering/exp_zn_h2_multibranch_steering.py",
    "experiments/zn_h3_living_hippocampus/exp_zn_h3_living_hippocampus.py",
    "experiments/zn_h4_compositional_hippocampus/exp_zn_h4_compositional_hippocampus.py",
)

# 8 STRICTLY DISTINCT held-out TEST countries (zero train overlap, zero repeated country ->
# exact 2^8 = 256 country-level sign-flip resolution, min 6-test Holm p = 6/256 = 0.02344!).
# Every Phase 1..4 language and currency value has nonzero support in the 26 TRAIN countries,
# AND every Phase 2, 3, 4 compositional pair `(language, currency)` (24/24 shifted states!)
# is programmatically verified strictly ABSENT from all 26 training countries (0/24 overlap!).
# Balanced schedule: 4 countries shift L->C->L; 4 countries shift C->L->C.
COMPOSITIONAL_SCENARIOS: Tuple[Dict[str, Any], ...] = (
    {
        "scenario_id": "portugal_comp_lcl",
        "entity": "Portugal",
        "phases": (
            {"language": "Portuguese", "currency": "euro"},
            {"language": "Spanish", "currency": "euro"},
            {"language": "Spanish", "currency": "yen"},
            {"language": "Portuguese", "currency": "yen"},
        ),
        "active_schedule": ("language", "currency", "language"),
    },
    {
        "scenario_id": "mexico_comp_lcl",
        "entity": "Mexico",
        "phases": (
            {"language": "Spanish", "currency": "peso"},
            {"language": "French", "currency": "peso"},
            {"language": "French", "currency": "dollar"},
            {"language": "Spanish", "currency": "dollar"},
        ),
        "active_schedule": ("language", "currency", "language"),
    },
    {
        "scenario_id": "spain_comp_clc",
        "entity": "Spain",
        "phases": (
            {"language": "Spanish", "currency": "euro"},
            {"language": "Spanish", "currency": "pound"},
            {"language": "German", "currency": "pound"},
            {"language": "German", "currency": "dollar"},
        ),
        "active_schedule": ("currency", "language", "currency"),
    },
    {
        "scenario_id": "uk_comp_clc",
        "entity": "United Kingdom",
        "phases": (
            {"language": "English", "currency": "pound"},
            {"language": "English", "currency": "yen"},
            {"language": "French", "currency": "yen"},
            {"language": "French", "currency": "pound"},
        ),
        "active_schedule": ("currency", "language", "currency"),
    },
    {
        "scenario_id": "australia_comp_lcl",
        "entity": "Australia",
        "phases": (
            {"language": "English", "currency": "dollar"},
            {"language": "Italian", "currency": "dollar"},
            {"language": "Italian", "currency": "pound"},
            {"language": "English", "currency": "pound"},
        ),
        "active_schedule": ("language", "currency", "language"),
    },
    {
        "scenario_id": "ireland_comp_lcl",
        "entity": "Ireland",
        "phases": (
            {"language": "English", "currency": "euro"},
            {"language": "Russian", "currency": "euro"},
            {"language": "Russian", "currency": "dollar"},
            {"language": "Portuguese", "currency": "dollar"},
        ),
        "active_schedule": ("language", "currency", "language"),
    },
    {
        "scenario_id": "egypt_comp_clc",
        "entity": "Egypt",
        "phases": (
            {"language": "Arabic", "currency": "pound"},
            {"language": "Arabic", "currency": "euro"},
            {"language": "Spanish", "currency": "euro"},
            {"language": "Spanish", "currency": "dollar"},
        ),
        "active_schedule": ("currency", "language", "currency"),
    },
    {
        "scenario_id": "canada_comp_clc",
        "entity": "Canada",
        "phases": (
            {"language": "English", "currency": "dollar"},
            {"language": "English", "currency": "euro"},
            {"language": "Japanese", "currency": "euro"},
            {"language": "Japanese", "currency": "peso"},
        ),
        "active_schedule": ("currency", "language", "currency"),
    },
)

ALL_EVAL_ARMS: Tuple[str, ...] = COMPOSITIONAL_CONTROLLER_NAMES + ("haar_random",)

# Preregistered, trajectory-independent fixed distractors used ONLY when a relation
# has no prior historical change yet (e.g., Phase 2's untouched silent attribute).
# Strictly train-supported and verified absent from all 8 scenarios' Phase 1..4 states!
FIXED_PRECHANGE_DISTRACTOR: Dict[str, str] = {
    "language": "hindi",
    "currency": "rupee",
}


def _select_causal_competitor(
    phases: Sequence[Dict[str, str]],
    phase_num_1based: int,
    rel: str,
    want_val: str,
    active_rel: str,
    rumor_val: Optional[str],
) -> str:
    """
    Strictly causal (zero future lookahead) competing candidate for margin scoring:
      1. If `rel == active_rel` and `rumor_val is not None` (burst endpoint), use `rumor_val`.
      2. Otherwise, walk strictly BACKWARD through historical phases `phase_num_1based - 2 .. 0`
         and return the MOST RECENT distinct value (`!= want_val`).
      3. If `rel` has never changed prior to `phase_num_1based`, return the preregistered
         trajectory-independent distractor `FIXED_PRECHANGE_DISTRACTOR[rel]`.
    """
    if rel == active_rel and rumor_val is not None:
        return str(rumor_val).strip().lower()
    want_lc = str(want_val).strip().lower()
    for p_idx in range(int(phase_num_1based) - 2, -1, -1):
        cand = str(phases[p_idx][rel]).strip().lower()
        if cand != want_lc:
            return cand
    fallback = FIXED_PRECHANGE_DISTRACTOR[rel]
    _require(fallback != want_lc, f"Fixed distractor collision on {rel}={want_lc!r}")
    return fallback


def _find_train_only_full_swap_peer(
    core: LivingEntityAttributeHankelCore, rel: str, target_val_lc: str
) -> int:
    """
    Return deterministic index of a TRAIN-SPLIT entity carrying `target_val_lc` on `rel`.
    Restricting full-entity lookup strictly to the 26 training entities ensures the lookup
    population matches the exact 0/24 OOD training-pair disjointness guarantee.
    """
    for idx in core.train_idx:
        if str(core.entities[idx][rel]).strip().lower() == target_val_lc:
            return int(idx)
    raise ValueError(f"No train-only full-swap peer for {rel}={target_val_lc!r}")


def _require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise ValueError(msg)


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


def validate_compositional_scenarios(core: LivingEntityAttributeHankelCore) -> Dict[str, Any]:
    """
    Fail-closed validation of all 8 strictly distinct held-out compositional scenarios:
      - All 8 entities strictly distinct & strictly in `test_idx`.
      - All Phase 1 values match ground-truth entity attributes.
      - All Phase 1..4 values supported in the 26 TRAIN countries and in VALUE_SEMANTIC_ALIASES.
      - All 24 shifted Phase 2..4 `(language, currency)` pairs have 0 matches in the 26 TRAIN countries!
    """
    validate_cohort_and_pairs()
    _require(core.donor_continent_excluded, "Donor core must exclude continent")
    test_names = {core.entities[i]["name"] for i in core.test_idx}
    train_pairs = {
        (str(core.entities[i]["language"]).strip().lower(), str(core.entities[i]["currency"]).strip().lower())
        for i in core.train_idx
    }
    vocab_by_rel = {rel: set(_train_supported_relation_vocab(core, rel)[0]) for rel in MUTABLE_RELATIONS}

    seen_entities: set[str] = set()
    total_shifted_pairs = 0
    ood_shifted_pairs = 0

    for sc in COMPOSITIONAL_SCENARIOS:
        ent = sc["entity"]
        _require(ent in test_names, f"Scenario entity {ent!r} is not a held-out test country")
        _require(ent not in seen_entities, f"Duplicate entity {ent!r} breaks country-level independence")
        seen_entities.add(ent)

        ei = core.name_to_idx[ent]
        phases = sc["phases"]
        sched = sc["active_schedule"]
        _require(len(phases) == 4 and len(sched) == 3, f"Malformed phases/schedule on {sc['scenario_id']}")

        for rel in MUTABLE_RELATIONS:
            true_init = str(core.entities[ei][rel]).strip().lower()
            p0 = str(phases[0][rel]).strip().lower()
            _require(p0 == true_init, f"{sc['scenario_id']}: phase 1 {rel}={p0!r} != ground truth {true_init!r}")

        for p_idx, st in enumerate(phases):
            l_v = str(st["language"]).strip().lower()
            c_v = str(st["currency"]).strip().lower()
            _require(l_v in vocab_by_rel["language"], f"{sc['scenario_id']}: unsupported train language {l_v!r}")
            _require(c_v in vocab_by_rel["currency"], f"{sc['scenario_id']}: unsupported train currency {c_v!r}")
            _require(l_v != FIXED_PRECHANGE_DISTRACTOR["language"], f"{sc['scenario_id']} collides with fixed language distractor")
            _require(c_v != FIXED_PRECHANGE_DISTRACTOR["currency"], f"{sc['scenario_id']} collides with fixed currency distractor")
            _require(l_v in VALUE_SEMANTIC_ALIASES["language"], f"Missing language alias for {l_v!r}")
            _require(c_v in VALUE_SEMANTIC_ALIASES["currency"], f"Missing currency alias for {c_v!r}")
            if p_idx >= 1:
                total_shifted_pairs += 1
                _require(
                    (l_v, c_v) not in train_pairs,
                    f"{sc['scenario_id']} phase {p_idx + 1} pair {(l_v, c_v)} appears in train set (not OOD!)",
                )
                ood_shifted_pairs += 1

        for p_idx in range(1, 4):
            act = sched[p_idx - 1]
            sil = "currency" if act == "language" else "language"
            _require(
                str(phases[p_idx][act]).strip().lower() != str(phases[p_idx - 1][act]).strip().lower(),
                f"{sc['scenario_id']} phase {p_idx + 1} must change active {act}",
            )
            _require(
                str(phases[p_idx][sil]).strip().lower() == str(phases[p_idx - 1][sil]).strip().lower(),
                f"{sc['scenario_id']} phase {p_idx + 1} must preserve silent {sil}",
            )

    _require(len(seen_entities) == 8, f"Expected 8 distinct held-out countries, got {len(seen_entities)}")
    _require(ood_shifted_pairs == 24 and total_shifted_pairs == 24, "Expected 24/24 OOD shifted pairs")
    return {
        "n_distinct_test_countries": len(seen_entities),
        "n_shifted_compositional_states": total_shifted_pairs,
        "n_ood_shifted_compositional_states": ood_shifted_pairs,
        "train_pair_overlap_count": 0,
    }


def _run_compositional_scenario_streams(
    core: LivingEntityAttributeHankelCore,
    cfg: CompositionalHippocampusConfig,
    seed: int,
) -> Tuple[List[Dict[str, Any]], float]:
    """
    Step all 9 compositional controllers across all 8 distinct-country 96-tick
    streams strictly inside the external physics core.
    Verifies exact `0.0` anchor drift on all 26 training anchors!
    """
    rng = np.random.default_rng(seed)
    vocab_vals: Dict[str, List[str]] = {}
    vocab_feats: Dict[str, List[int]] = {}
    val_to_local: Dict[str, Dict[str, int]] = {}
    for rel in MUTABLE_RELATIONS:
        vs, fs = _train_supported_relation_vocab(core, rel)
        vocab_vals[rel] = vs
        vocab_feats[rel] = fs
        val_to_local[rel] = {v: i for i, v in enumerate(vs)}

    train_anchors_before = core.Z_all[core.train_idx].copy()
    max_anchor_drift = 0.0
    runs: List[Dict[str, Any]] = []

    for sc in COMPOSITIONAL_SCENARIOS:
        ent = sc["entity"]
        ei = core.name_to_idx[ent]
        phase_states_idx = [
            {
                rel: val_to_local[rel][str(st[rel]).strip().lower()]
                for rel in MUTABLE_RELATIONS
            }
            for st in sc["phases"]
        ]
        rel_n = {rel: len(vocab_vals[rel]) for rel in MUTABLE_RELATIONS}
        stream = generate_compositional_four_phase_stream(
            rel_n_candidates=rel_n,
            phase_states=phase_states_idx,
            active_rel_schedule=sc["active_schedule"],
            rng=rng,
            phase_len=24,
            ambient_noise_prob=0.15,
            burst_len=3,
        )
        suite = CompositionalControllerSuite(
            rel_n_candidates=rel_n,
            rel_init_idx=phase_states_idx[0],
            cfg=cfg,
        )

        weights_by_arm: Dict[str, List[Dict[str, np.ndarray]]] = {a: [] for a in COMPOSITIONAL_CONTROLLER_NAMES}
        z_by_arm: Dict[str, List[np.ndarray]] = {a: [] for a in COMPOSITIONAL_CONTROLLER_NAMES}
        w_orig = core.W_bonds[ei]

        for rel_ev, obs_idx in stream["events"]:
            w_step = suite.step(rel_ev, obs_idx)
            for arm in COMPOSITIONAL_CONTROLLER_NAMES:
                weights_by_arm[arm].append({r: w_step[arm][r].copy() for r in MUTABLE_RELATIONS})
                z_vec = apply_multi_relation_weights_to_donor_vector(
                    w_orig_entity=w_orig,
                    rel_to_feature_indices=vocab_feats,
                    rel_to_weights=w_step[arm],
                    Vr_basis=core.Vr_basis,
                )
                z_by_arm[arm].append(z_vec)

        drift = float(np.max(np.linalg.norm(core.Z_all[core.train_idx] - train_anchors_before, axis=1)))
        max_anchor_drift = max(max_anchor_drift, drift)
        _require(drift == 0.0, f"Non-zero train anchor drift detected: {drift}")

        runs.append(
            {
                "scenario": sc,
                "entity_idx": ei,
                "vocab_vals": vocab_vals,
                "stream": stream,
                "weights_by_arm": weights_by_arm,
                "z_by_arm": z_by_arm,
                "total_dk_clr": float(suite.total_dk_clr),
            }
        )

    return runs, max_anchor_drift


# --------------------------------------------------------------------------- #
# Mode 1: Deterministic 16-World Pure-NumPy Synthetic Recipient Dry-Run
# --------------------------------------------------------------------------- #


def run_dryrun_benchmark(n_worlds: int = 16, base_seed: int = 20261224) -> Dict[str, Any]:
    """
    Deterministic pure-NumPy 16-world nonlinear synthetic recipient benchmark
    (`-IB == -IBO` 0-byte parity) testing compositional multi-fact steering,
    24-tick silent-gap retention, 3-tick rumor-burst immunity, and early reversal
    agility with exact paired sign-flip + Holm-Bonferroni p-values across 16 worlds.
    """
    cfg = CompositionalHippocampusConfig()
    core = LivingEntityAttributeHankelCore.build(COUNTRY_COHORT, dim_max=25)
    ood_info = validate_compositional_scenarios(core)

    rng_world = np.random.default_rng(base_seed)
    n_ent = len(core.entities)
    n_donor = len(core.feature_names)
    cont_vals = sorted(set(str(e["continent"]).strip().lower() for e in core.entities))
    cont_idx_map = {c: j for j, c in enumerate(cont_vals)}
    n_cont = len(cont_vals)
    n_world = n_donor + n_cont

    # Build nonlinear synthetic recipient with orthogonal compositional feature axes (same family as ZN-H3)
    W_world = np.zeros((n_ent, n_world), dtype=np.float64)
    W_world[:, :n_donor] = 0.75 * core.W_bonds
    for i, e in enumerate(core.entities):
        W_world[i, n_donor + cont_idx_map[str(e["continent"]).strip().lower()]] = 0.25

    d_amb = max(96, n_world + 16)
    Q_full = sample_haar_orthogonal(d_amb, rng_world, det=-1)
    E_world = Q_full[:, :n_world]
    h_offset = 0.25 * rng_world.standard_normal((1, d_amb))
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
        hc = _norm_vec(np.asarray(h_vec, dtype=np.float64).reshape(-1) - h_offset.reshape(-1))
        if rel == "capital":
            logits = beta * (H_unit @ hc)
            vs = cap_names
        elif rel == "continent":
            logits = beta * (E_world[:, cont_cols].T @ hc)
            vs = cont_vals
        else:
            logits = beta * (E_world[:, explicit_cols[rel]].T @ hc)
            vs = explicit_vals[rel]
        logits = logits - float(np.max(logits))
        probs = np.exp(logits)
        probs = probs / float(np.sum(probs))
        best_i = int(np.argmax(probs))
        return vs[best_i], {vs[k]: float(probs[k]) for k in range(len(vs))}

    base_hits = [
        int(_query(H_native[ti], r)[0] == str(core.entities[ti][r]).strip().lower())
        for ti in core.test_idx
        for r in ALL_RELATIONS
    ]
    base_recall = float(np.mean(base_hits))

    mp = RigidCenteredShellMap.fit(core.Z_all[core.train_idx], H_native[core.train_idx], d_proj=core.dim_eff)
    R_haar = sample_haar_orthogonal(mp.d_eff, rng_world, det=+1)

    lam_base = 0.15
    per_world: List[Dict[str, Any]] = []
    max_anchor_drift_all = 0.0

    for w_idx in range(n_worlds):
        w_seed = base_seed + 1009 * (w_idx + 1)
        sc_runs, drift = _run_compositional_scenario_streams(core, cfg, seed=w_seed)
        max_anchor_drift_all = max(max_anchor_drift_all, drift)

        arm_stats: Dict[str, Dict[str, List[float]]] = {
            arm: {
                "joint_comp_acc": [],
                "joint_comp_margin": [],
                "silent_ph34_all_acc": [],
                "silent_ph34_all_margin": [],
                "silent_23tick_acc": [],
                "silent_23tick_margin": [],
                "burst3_active_acc": [],
                "burst3_active_margin": [],
                "early_rev_active_acc": [],
                "early_rev_active_margin": [],
                "steady_joint_acc": [],
                "collat_continent_acc": [],
            }
            for arm in ALL_EVAL_ARMS
        }
        train_full_swap_joint_acc: List[float] = []
        train_full_swap_collat: List[float] = []

        for sr in sc_runs:
            sc = sr["scenario"]
            ei = sr["entity_idx"]
            e_rec = core.entities[ei]
            vocab_vals = sr["vocab_vals"]
            stream = sr["stream"]
            true_states: List[Dict[str, int]] = stream["true_states"]

            for ck in stream["checkpoints"]:
                t = int(ck["tick"])
                ph = int(ck["phase"])
                kind = str(ck["kind"])
                act = str(ck["active_rel"])
                sil = str(ck["silent_rel"])
                rumor_idx = ck["rumor_val_idx"]
                want_by_rel = {r: vocab_vals[r][true_states[t][r]] for r in MUTABLE_RELATIONS}
                rumor_str = vocab_vals[act][int(rumor_idx)] if rumor_idx is not None else None

                # Strictly causal competing value (zero future lookahead; most recent historical value)
                comp_by_rel: Dict[str, str] = {
                    r: _select_causal_competitor(sc["phases"], ph, r, want_by_rel[r], act, rumor_str)
                    for r in MUTABLE_RELATIONS
                }

                for arm in ALL_EVAL_ARMS:
                    src_arm = "living_clr" if arm == "haar_random" else arm
                    R_ovr = R_haar if arm == "haar_random" else None
                    z_vec = sr["z_by_arm"][src_arm][t]
                    h_eff = (1.0 - lam_base) * mp.transform_centered_shell(z_vec, R_override=R_ovr)[0] + lam_base * H_native[ei]

                    hits_r: Dict[str, float] = {}
                    mrg_r: Dict[str, float] = {}
                    for r in MUTABLE_RELATIONS:
                        pred_v, pmap = _query(h_eff, r)
                        hits_r[r] = float(pred_v == want_by_rel[r])
                        mrg_r[r] = math.log(max(pmap.get(want_by_rel[r], 1e-12), 1e-12)) - math.log(
                            max(pmap.get(comp_by_rel[r], 1e-12), 1e-12)
                        )

                    joint_hit = float(hits_r["language"] == 1.0 and hits_r["currency"] == 1.0)
                    joint_mrg = 0.5 * (mrg_r["language"] + mrg_r["currency"])
                    arm_stats[arm]["joint_comp_acc"].append(joint_hit)
                    arm_stats[arm]["joint_comp_margin"].append(joint_mrg)

                    if ph >= 3:
                        # In Phases 3 and 4, the silent attribute was shifted in an earlier phase!
                        arm_stats[arm]["silent_ph34_all_acc"].append(hits_r[sil])
                        arm_stats[arm]["silent_ph34_all_margin"].append(mrg_r[sil])
                        if kind.endswith("_steady_silent"):
                            arm_stats[arm]["silent_23tick_acc"].append(hits_r[sil])
                            arm_stats[arm]["silent_23tick_margin"].append(mrg_r[sil])
                    if kind.endswith("_burst3"):
                        arm_stats[arm]["burst3_active_acc"].append(hits_r[act])
                        arm_stats[arm]["burst3_active_margin"].append(mrg_r[act])
                    elif kind.endswith("_early_rev"):
                        arm_stats[arm]["early_rev_active_acc"].append(hits_r[act])
                        arm_stats[arm]["early_rev_active_margin"].append(mrg_r[act])
                    elif kind.endswith("_steady_silent"):
                        arm_stats[arm]["steady_joint_acc"].append(joint_hit)
                        cont_pred, _ = _query(h_eff, "continent")
                        arm_stats[arm]["collat_continent_acc"].append(
                            float(cont_pred == str(e_rec["continent"]).strip().lower())
                        )

                # Training-only full-entity swap control at steady checkpoints
                if ck["eval_collateral"]:
                    peer_i = _find_train_only_full_swap_peer(core, act, want_by_rel[act])
                    h_full = (1.0 - lam_base) * mp.transform_centered_shell(core.Z_all[peer_i])[0] + lam_base * H_native[ei]
                    l_hit = float(_query(h_full, "language")[0] == want_by_rel["language"])
                    c_hit = float(_query(h_full, "currency")[0] == want_by_rel["currency"])
                    train_full_swap_joint_acc.append(float(l_hit == 1.0 and c_hit == 1.0))
                    cont_hit = float(_query(h_full, "continent")[0] == str(e_rec["continent"]).strip().lower())
                    train_full_swap_collat.append(cont_hit)

        per_world.append(
            {
                "world_idx": w_idx,
                "seed": w_seed,
                "train_only_full_swap_steady_joint_acc": float(np.mean(train_full_swap_joint_acc)),
                "train_only_full_swap_collat_continent": float(np.mean(train_full_swap_collat)),
                "arms": {arm: {k: float(np.mean(v)) for k, v in d.items()} for arm, d in arm_stats.items()},
            }
        )

    def _diffs(fn) -> np.ndarray:
        return np.asarray([float(fn(w)) for w in per_world], dtype=np.float64)

    raw_p: Dict[str, float] = {
        "H1_clr_vs_frozen_compositional_margin": _exact_sign_flip_pvalue(
            _diffs(lambda w: w["arms"]["living_clr"]["joint_comp_margin"] - w["arms"]["frozen_dK_zero"]["joint_comp_margin"])
        ),
        "H2_clr_vs_global_win11_silent_margin": _exact_sign_flip_pvalue(
            _diffs(lambda w: w["arms"]["living_clr"]["silent_ph34_all_margin"] - w["arms"]["global_win11_majority"]["silent_ph34_all_margin"])
        ),
        "H3_clr_vs_per_attr_win5_burst3_margin": _exact_sign_flip_pvalue(
            _diffs(lambda w: w["arms"]["living_clr"]["burst3_active_margin"] - w["arms"]["per_attr_win5_majority"]["burst3_active_margin"])
        ),
        "H4_clr_vs_argmax_ema_burst3_margin": _exact_sign_flip_pvalue(
            _diffs(lambda w: w["arms"]["living_clr"]["burst3_active_margin"] - w["arms"]["argmax_ema"]["burst3_active_margin"])
        ),
        "H5_clr_vs_linear_ema_burst3_margin": _exact_sign_flip_pvalue(
            _diffs(lambda w: w["arms"]["living_clr"]["burst3_active_margin"] - w["arms"]["linear_ema"]["burst3_active_margin"])
        ),
        "H6_clr_vs_per_attr_win11_early_rev_margin": _exact_sign_flip_pvalue(
            _diffs(lambda w: w["arms"]["living_clr"]["early_rev_active_margin"] - w["arms"]["per_attr_win11_majority"]["early_rev_active_margin"])
        ),
    }
    holm_p = _holm_bonferroni(raw_p)

    summary_arms: Dict[str, Dict[str, float]] = {}
    for arm in ALL_EVAL_ARMS:
        keys = list(per_world[0]["arms"][arm].keys())
        summary_arms[arm] = {k: float(np.mean([w["arms"][arm][k] for w in per_world])) for k in keys}
    mean_full_joint = float(np.mean([w["train_only_full_swap_steady_joint_acc"] for w in per_world]))
    mean_full_collat = float(np.mean([w["train_only_full_swap_collat_continent"] for w in per_world]))

    clr_s = summary_arms["living_clr"]
    frz_s = summary_arms["frozen_dK_zero"]
    g11_s = summary_arms["global_win11_majority"]
    pw5_s = summary_arms["per_attr_win5_majority"]
    pw11_s = summary_arms["per_attr_win11_majority"]
    aema_s = summary_arms["argmax_ema"]
    haar_s = summary_arms["haar_random"]

    passed = bool(
        core.donor_continent_excluded
        and base_recall == 1.0
        and mp.orth_err <= 1e-12
        and max_anchor_drift_all == 0.0
        and all(p <= 0.01 for p in holm_p.values())
        and clr_s["joint_comp_acc"] >= 0.50
        and clr_s["joint_comp_acc"] > frz_s["joint_comp_acc"] + 0.45
        and clr_s["silent_ph34_all_acc"] > g11_s["silent_ph34_all_acc"] + 0.45
        and clr_s["silent_23tick_acc"] > g11_s["silent_23tick_acc"] + 0.65
        and clr_s["burst3_active_acc"] > pw5_s["burst3_active_acc"] + 0.50
        and clr_s["burst3_active_acc"] > aema_s["burst3_active_acc"] + 0.50
        and clr_s["early_rev_active_margin"] > pw11_s["early_rev_active_margin"] + 0.50
        and clr_s["steady_joint_acc"] > mean_full_joint + 0.45
        and clr_s["joint_comp_acc"] > haar_s["joint_comp_acc"] + 0.40
    )

    return {
        "passed": passed,
        "n_worlds": n_worlds,
        "ood_verification": ood_info,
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
            "global_win_len": cfg.global_win_len,
            "per_attr_short_win": cfg.per_attr_short_win,
            "per_attr_mid_win": cfg.per_attr_mid_win,
            "per_attr_long_win": cfg.per_attr_long_win,
            "fixed_prechange_distractor": dict(FIXED_PRECHANGE_DISTRACTOR),
        },
        "raw_pvalues": raw_p,
        "holm_pvalues": holm_p,
        "mean_train_only_full_swap_steady_joint_acc": mean_full_joint,
        "mean_train_only_full_swap_collat_continent": mean_full_collat,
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
    seed: int = 20261224,
) -> Dict[str, Any]:
    """
    Attach the compositional multi-fact Living External Hippocampus behind a
    FROZEN rigid orthogonal bridge `R in O(25)` (`0.0` anchor drift, `0` LLM
    weight updates, `0` context tokens added!) to a real frozen open LLM.
    Queries BOTH `language` AND `currency` (plus untouched collateral `continent`)
    from ONE single-token injection into the shared question-blind prefix.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = CompositionalHippocampusConfig()
    core = LivingEntityAttributeHankelCore.build(COUNTRY_COHORT, dim_max=25)
    ood_info = validate_compositional_scenarios(core)
    rng = np.random.default_rng(seed)

    sc_runs, max_anchor_drift = _run_compositional_scenario_streams(core, cfg, seed=seed)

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

    # Bit-exact deterministic forward-pass cache keyed by `(prompt, subject, exact_vec_bytes)`!
    # Avoids redundant identical MPS forward passes when two arms or checkpoints share the exact
    # same bit-identical injected vector while preserving 100% identical outputs.
    gen_cache: Dict[Tuple[str, bytes], Tuple[str, np.ndarray]] = {}
    cont_lp_cache: Dict[Tuple[str, bytes, str], float] = {}

    def _score_continuation_logprob(
        prompt: str,
        prompt_ids: List[int],
        subj_idx: int,
        vec_bytes: bytes,
        inject_vec_t: Any,
        candidate_str: str,
    ) -> float:
        ckey = (prompt, vec_bytes, candidate_str.strip().lower())
        if ckey in cont_lp_cache:
            return cont_lp_cache[ckey]
        c_ids = tokenizer(" " + candidate_str.strip(), add_special_tokens=False)["input_ids"]
        if not c_ids:
            cont_lp_cache[ckey] = -100.0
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
        cont_lp_cache[ckey] = float(total_lp)
        return float(total_lp)

    def _run_injected(
        prompt: str,
        subject: str,
        inject_vec: np.ndarray,
        score_candidates: Optional[Sequence[str]] = None,
    ) -> Tuple[str, Dict[str, float]]:
        ids, si = _locate_subject_last_token_idx(tokenizer, prompt, subject)
        vec_arr = np.asarray(inject_vec, dtype=np.float64)
        vec_bytes = vec_arr.tobytes()
        vec_t = torch.tensor(vec_arr, dtype=dtype, device=device)
        gkey = (prompt, vec_bytes)

        if gkey in gen_cache:
            gen_txt, first_lp_np = gen_cache[gkey]
        else:
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            plen = len(ids)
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
            first_lp_np = torch.log_softmax(gen_out.scores[0][0].float(), dim=-1).cpu().numpy()
            gen_cache[gkey] = (gen_txt, first_lp_np)

        cand_lp: Dict[str, float] = {}
        if score_candidates:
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
                    cand_lp[key] = float(first_lp_np[c_ids[0]])
                else:
                    cand_lp[key] = _score_continuation_logprob(prompt, ids, si, vec_bytes, vec_t, cand)
        return gen_txt, cand_lp

    # Stage 1: Capture train subject states & verify exact 0.0 prefix causal invariance
    d_model = int(model.config.hidden_size)
    H_subj = np.zeros((len(core.entities), d_model), dtype=np.float64)
    scenario_entities = {sc["entity"] for sc in COMPOSITIONAL_SCENARIOS}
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
                    "language": _match_aliases(txt_lang, _aliases_for_rel_value(core, "language", str(e["language"]).strip().lower())),
                    "currency": _match_aliases(txt_curr, _aliases_for_rel_value(core, "currency", str(e["currency"]).strip().lower())),
                    "continent": _match_aliases(txt_cont, e["aliases"]["continent"]),
                }

    _require(max_prefix_diff == 0.0, f"Subject prefix causal invariance violated: {max_prefix_diff}")

    # Fit ONE frozen orthogonal Procrustes bridge strictly on the 26 TRAIN countries!
    mp = RigidCenteredShellMap.fit(core.Z_all[core.train_idx], H_subj[core.train_idx], d_proj=core.dim_eff)
    R_haar = sample_haar_orthogonal(mp.d_eff, rng, det=+1)

    # Stage 2: Query the FROZEN LLM live at all 9 unannounced shifted checkpoints per country
    # (BOTH `language` and `currency` from the EXACT SAME single-token injection!)
    arm_agg: Dict[str, Dict[str, List[float]]] = {
        arm: {
            "joint_comp_hit": [],
            "mean_branch_hit": [],
            "lang_hit": [],
            "curr_hit": [],
            "joint_comp_margin": [],
            "silent_ph34_all_hit": [],
            "silent_ph34_all_margin": [],
            "silent_23tick_hit": [],
            "silent_23tick_margin": [],
            "burst3_active_hit": [],
            "burst3_active_margin": [],
            "burst3_hijacked_by_rumor": [],
            "early_rev_active_hit": [],
            "early_rev_active_margin": [],
            "steady_joint_hit": [],
            "collat_continent_hit": [],
        }
        for arm in ALL_EVAL_ARMS
    }
    train_full_swap_steady_joint_list: List[float] = []
    train_full_swap_collat_list: List[float] = []
    scenario_reports: List[Dict[str, Any]] = []

    for sr in sc_runs:
        sc = sr["scenario"]
        ent = sc["entity"]
        ei = sr["entity_idx"]
        e_rec = core.entities[ei]
        vocab_vals = sr["vocab_vals"]
        stream = sr["stream"]
        true_states: List[Dict[str, int]] = stream["true_states"]

        prompts_by_rel = {r: PROMPT_TEMPLATES[r].format(subject=ent) for r in ("language", "currency", "continent")}
        ck_records: List[Dict[str, Any]] = []

        for ck in stream["checkpoints"]:
            t = int(ck["tick"])
            ph = int(ck["phase"])
            kind = str(ck["kind"])
            act = str(ck["active_rel"])
            sil = str(ck["silent_rel"])
            sil_ticks = int(ck["silent_ticks_elapsed"])
            rumor_idx = ck["rumor_val_idx"]
            want_by_rel = {r: vocab_vals[r][true_states[t][r]] for r in MUTABLE_RELATIONS}
            rumor_val_str = vocab_vals[act][int(rumor_idx)] if rumor_idx is not None else None

            # Strictly causal competing candidate (zero future lookahead)
            comp_by_rel: Dict[str, str] = {
                r: _select_causal_competitor(sc["phases"], ph, r, want_by_rel[r], act, rumor_val_str)
                for r in MUTABLE_RELATIONS
            }

            ck_arms: Dict[str, Any] = {}
            for arm in ALL_EVAL_ARMS:
                src_arm = "living_clr" if arm == "haar_random" else arm
                R_ovr = R_haar if arm == "haar_random" else None
                z_vec = sr["z_by_arm"][src_arm][t]
                h_inj = mp.transform_centered_shell(z_vec, R_override=R_ovr)[0]

                rel_out: Dict[str, Any] = {}
                for r in MUTABLE_RELATIONS:
                    want_v = want_by_rel[r]
                    comp_v = comp_by_rel[r]
                    cands = [want_v, comp_v]
                    gen_txt, lp_map = _run_injected(prompts_by_rel[r], ent, h_inj, score_candidates=cands)
                    hit = _match_aliases(gen_txt, _aliases_for_rel_value(core, r, want_v))
                    mrg = float(lp_map[want_v] - lp_map[comp_v])
                    hijack = False
                    if r == act and rumor_val_str is not None:
                        hijack = _match_aliases(gen_txt, _aliases_for_rel_value(core, act, rumor_val_str))
                    rel_out[r] = {
                        "gen": gen_txt,
                        "hit": bool(hit),
                        "margin": mrg,
                        "hijacked_by_rumor": bool(hijack),
                    }

                joint_hit = bool(rel_out["language"]["hit"] and rel_out["currency"]["hit"])
                joint_mrg = 0.5 * (rel_out["language"]["margin"] + rel_out["currency"]["margin"])

                collat_rec: Optional[Dict[str, Any]] = None
                if ck["eval_collateral"]:
                    cont_txt, _ = _run_injected(prompts_by_rel["continent"], ent, h_inj, score_candidates=None)
                    cont_hit = _match_aliases(cont_txt, e_rec["aliases"]["continent"])
                    collat_rec = {"continent_gen": cont_txt, "continent_hit": bool(cont_hit)}
                    arm_agg[arm]["collat_continent_hit"].append(float(cont_hit))

                ck_arms[arm] = {
                    "language": rel_out["language"],
                    "currency": rel_out["currency"],
                    "joint_hit": joint_hit,
                    "joint_margin": joint_mrg,
                    "collateral": collat_rec,
                }

                arm_agg[arm]["joint_comp_hit"].append(float(joint_hit))
                arm_agg[arm]["mean_branch_hit"].append(
                    0.5 * (float(rel_out["language"]["hit"]) + float(rel_out["currency"]["hit"]))
                )
                arm_agg[arm]["lang_hit"].append(float(rel_out["language"]["hit"]))
                arm_agg[arm]["curr_hit"].append(float(rel_out["currency"]["hit"]))
                arm_agg[arm]["joint_comp_margin"].append(joint_mrg)

                if ph >= 3:
                    arm_agg[arm]["silent_ph34_all_hit"].append(float(rel_out[sil]["hit"]))
                    arm_agg[arm]["silent_ph34_all_margin"].append(float(rel_out[sil]["margin"]))
                    if kind.endswith("_steady_silent"):
                        arm_agg[arm]["silent_23tick_hit"].append(float(rel_out[sil]["hit"]))
                        arm_agg[arm]["silent_23tick_margin"].append(float(rel_out[sil]["margin"]))
                if kind.endswith("_burst3"):
                    arm_agg[arm]["burst3_active_hit"].append(float(rel_out[act]["hit"]))
                    arm_agg[arm]["burst3_active_margin"].append(float(rel_out[act]["margin"]))
                    arm_agg[arm]["burst3_hijacked_by_rumor"].append(float(rel_out[act]["hijacked_by_rumor"]))
                elif kind.endswith("_early_rev"):
                    arm_agg[arm]["early_rev_active_hit"].append(float(rel_out[act]["hit"]))
                    arm_agg[arm]["early_rev_active_margin"].append(float(rel_out[act]["margin"]))
                elif kind.endswith("_steady_silent"):
                    arm_agg[arm]["steady_joint_hit"].append(float(joint_hit))

            train_full_swap_rec: Optional[Dict[str, Any]] = None
            if ck["eval_collateral"]:
                peer_i = _find_train_only_full_swap_peer(core, act, want_by_rel[act])
                h_full = mp.transform_centered_shell(core.Z_all[peer_i])[0]
                l_txt, _ = _run_injected(prompts_by_rel["language"], ent, h_full, score_candidates=None)
                c_txt, _ = _run_injected(prompts_by_rel["currency"], ent, h_full, score_candidates=None)
                k_txt, _ = _run_injected(prompts_by_rel["continent"], ent, h_full, score_candidates=None)
                l_hit = _match_aliases(l_txt, _aliases_for_rel_value(core, "language", want_by_rel["language"]))
                c_hit = _match_aliases(c_txt, _aliases_for_rel_value(core, "currency", want_by_rel["currency"]))
                k_hit = _match_aliases(k_txt, e_rec["aliases"]["continent"])
                fs_joint = bool(l_hit and c_hit)
                train_full_swap_steady_joint_list.append(float(fs_joint))
                train_full_swap_collat_list.append(float(k_hit))
                train_full_swap_rec = {
                    "lookup_pool": "train_only_26_countries",
                    "peer_entity": core.entities[peer_i]["name"],
                    "language_gen": l_txt,
                    "language_hit": bool(l_hit),
                    "currency_gen": c_txt,
                    "currency_hit": bool(c_hit),
                    "joint_hit": fs_joint,
                    "continent_gen": k_txt,
                    "continent_hit": bool(k_hit),
                }

            ck_records.append(
                {
                    "tick": t,
                    "phase": ph,
                    "kind": kind,
                    "active_rel": act,
                    "silent_rel": sil,
                    "silent_ticks_elapsed": sil_ticks,
                    "want": want_by_rel,
                    "comp": comp_by_rel,
                    "rumor_val": rumor_val_str,
                    "arms": ck_arms,
                    "train_only_full_entity_swap": train_full_swap_rec,
                }
            )

        scenario_reports.append(
            {
                "scenario_id": sc["scenario_id"],
                "entity": ent,
                "active_schedule": list(sc["active_schedule"]),
                "phases": [dict(p) for p in sc["phases"]],
                "total_dk_clr": float(sr["total_dk_clr"]),
                "checkpoints": ck_records,
            }
        )

    # Strictly independent country-level paired inference (N = 8 distinct countries, 2^8 = 256)
    def _country_paired(arm_b: str, metric_kind: str) -> Dict[str, Any]:
        country_diffs: List[float] = []
        ck_diffs: List[float] = []
        for sr_rep in scenario_reports:
            ds: List[float] = []
            for ck in sr_rep["checkpoints"]:
                ph = int(ck["phase"])
                kind = str(ck["kind"])
                act = str(ck["active_rel"])
                sil = str(ck["silent_rel"])
                if metric_kind == "joint_shifted":
                    d = float(ck["arms"]["living_clr"]["joint_margin"] - ck["arms"][arm_b]["joint_margin"])
                    ds.append(d)
                elif metric_kind == "silent_ph34" and ph >= 3:
                    d = float(ck["arms"]["living_clr"][sil]["margin"] - ck["arms"][arm_b][sil]["margin"])
                    ds.append(d)
                elif metric_kind == "burst3_active" and kind.endswith("_burst3"):
                    d = float(ck["arms"]["living_clr"][act]["margin"] - ck["arms"][arm_b][act]["margin"])
                    ds.append(d)
                elif metric_kind == "early_rev_active" and kind.endswith("_early_rev"):
                    d = float(ck["arms"]["living_clr"][act]["margin"] - ck["arms"][arm_b][act]["margin"])
                    ds.append(d)
            _require(len(ds) > 0, f"Empty checkpoint slice for {arm_b} / {metric_kind}")
            country_diffs.append(float(np.mean(ds)))
            ck_diffs.extend(ds)
        return {
            "n_countries": len(country_diffs),
            "countries_clr_better": int(sum(1 for d in country_diffs if d > 0.0)),
            "n_checkpoints": len(ck_diffs),
            "checkpoints_clr_better": int(sum(1 for d in ck_diffs if d > 0.0)),
            "mean_margin_diff": float(np.mean(country_diffs)),
            "exact_signflip_p": _exact_sign_flip_pvalue(country_diffs),
        }

    paired_comps = {
        "H1_clr_vs_frozen_compositional_margin": _country_paired("frozen_dK_zero", "joint_shifted"),
        "H2_clr_vs_global_win11_silent_margin": _country_paired("global_win11_majority", "silent_ph34"),
        "H3_clr_vs_per_attr_win5_burst3_margin": _country_paired("per_attr_win5_majority", "burst3_active"),
        "H4_clr_vs_argmax_ema_burst3_margin": _country_paired("argmax_ema", "burst3_active"),
        "H5_clr_vs_linear_ema_burst3_margin": _country_paired("linear_ema", "burst3_active"),
        "H6_clr_vs_per_attr_win11_early_rev_margin": _country_paired("per_attr_win11_majority", "early_rev_active"),
    }
    holm_p = _holm_bonferroni({k: v["exact_signflip_p"] for k, v in paired_comps.items()})
    for k, pv in holm_p.items():
        paired_comps[k]["holm_p"] = pv

    summary_arms = {
        arm: {k: float(np.mean(v)) for k, v in d.items() if len(v) > 0}
        for arm, d in arm_agg.items()
    }
    base_rec_mean = float(np.mean([float(ok) for d in base_recall.values() for ok in d.values()]))
    mean_fs_joint = float(np.mean(train_full_swap_steady_joint_list))
    mean_fs_collat = float(np.mean(train_full_swap_collat_list))

    # Separated, transparent pre-registered acceptance gates (no opaque margin-only pass!)
    clr_s = summary_arms["living_clr"]
    frz_s = summary_arms["frozen_dK_zero"]
    haar_s = summary_arms["haar_random"]
    per_test_holm_passed = {k: bool(v < 0.05) for k, v in holm_p.items()}
    per_test_pos_margin = {k: bool(paired_comps[k]["mean_margin_diff"] > 0.0) for k in paired_comps}

    structural_custody_passed = bool(
        core.donor_continent_excluded
        and max_prefix_diff == 0.0
        and max_anchor_drift == 0.0
        and mp.orth_err <= 1e-12
    )
    compositional_joint_hit_passed = bool(
        clr_s["joint_comp_hit"] > frz_s["joint_comp_hit"]
        and clr_s["steady_joint_hit"] > mean_fs_joint
        and clr_s["joint_comp_hit"] > haar_s["joint_comp_hit"]
    )
    margin_superiority_passed = bool(
        all(per_test_pos_margin.values())
        and paired_comps["H1_clr_vs_frozen_compositional_margin"]["mean_margin_diff"] > 1.0
        and paired_comps["H2_clr_vs_global_win11_silent_margin"]["mean_margin_diff"] > 1.0
        and paired_comps["H3_clr_vs_per_attr_win5_burst3_margin"]["mean_margin_diff"] > 1.0
        and paired_comps["H4_clr_vs_argmax_ema_burst3_margin"]["mean_margin_diff"] > 1.0
    )
    holm_6of6_confirmed = bool(all(per_test_holm_passed.values()))
    evaluation_gates = {
        "structural_custody_passed": structural_custody_passed,
        "compositional_joint_hit_passed": compositional_joint_hit_passed,
        "margin_superiority_passed": margin_superiority_passed,
        "holm_6of6_confirmed": holm_6of6_confirmed,
        "holm_passed_count": int(sum(1 for ok in per_test_holm_passed.values() if ok)),
        "per_test_holm_passed": per_test_holm_passed,
        "per_test_pos_margin": per_test_pos_margin,
        "confirmatory_all_gates_passed": bool(
            structural_custody_passed
            and compositional_joint_hit_passed
            and margin_superiority_passed
            and holm_6of6_confirmed
        ),
    }

    return {
        "model_key": model_key,
        "layer_idx": int(layer_idx),
        "d_model": d_model,
        "device": device,
        "ood_verification": ood_info,
        "fixed_prechange_distractor": dict(FIXED_PRECHANGE_DISTRACTOR),
        "donor_continent_excluded": bool(core.donor_continent_excluded),
        "zero_context_tokens_added_to_llm": True,
        "max_subject_prefix_causal_invariance_diff": float(max_prefix_diff),
        "procrustes_dim_eff": int(mp.d_eff),
        "procrustes_orth_err": float(mp.orth_err),
        "max_anchor_drift": float(max_anchor_drift),
        "baseline_recall_mean": base_rec_mean,
        "baseline_recall_per_entity": base_recall,
        "mean_train_only_full_swap_steady_joint_hit": mean_fs_joint,
        "mean_train_only_full_swap_collat_continent": mean_fs_collat,
        "summary_by_arm": summary_arms,
        "paired_scenario_comparisons": paired_comps,
        "paired_scenario_holm_pvalues": holm_p,
        "evaluation_gates": evaluation_gates,
        "cache_stats": {
            "unique_gen_forward_passes": len(gen_cache),
            "unique_multitoken_cont_passes": len(cont_lp_cache),
        },
        "scenarios": scenario_reports,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="ZN-H4: Compositional Multi-Fact & Long-Horizon Living External Hippocampus")
    ap.add_argument("--mode", choices=["dry-run", "live-llm"], default="dry-run")
    ap.add_argument("--models", type=str, default="llama3_8b", help="Comma-separated model keys for live-llm mode")
    ap.add_argument("--model-path", type=str, default=None, help="Optional single local path/repo override")
    ap.add_argument("--layer-idx", type=int, default=None, help="Optional layer override for single model")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    ap.add_argument("--local-files-only", action="store_true", help="Load HuggingFace weights strictly from local cache")
    ap.add_argument("--n-worlds", type=int, default=16, help="Number of worlds in dry-run benchmark")
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--confirmatory", action="store_true", help="Fail closed if Git HEAD is dirty")
    args = ap.parse_args(argv)

    git_info = get_git_info()
    if args.confirmatory:
        _require(not git_info["dirty"], "Refusing --confirmatory run on a dirty Git worktree!")

    bundle_manifest, bundle_sha = compute_bundle_manifest()
    out_path = Path(args.out) if args.out else (DEFAULT_DRYRUN_RECEIPT if args.mode == "dry-run" else DEFAULT_LIVE_RECEIPT)

    receipt: Dict[str, Any] = {
        "schema_version": "zn_h4_compositional_hippocampus_v1",
        "experiment": "ZN-H4",
        "mode": args.mode,
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "confirmatory": bool(args.confirmatory),
        "git": git_info,
        "pre_run_bundle_sha256": bundle_sha,
        "bundle_manifest": bundle_manifest,
    }

    if args.mode == "dry-run":
        dry = run_dryrun_benchmark(n_worlds=args.n_worlds, base_seed=args.seed)
        receipt["dryrun_benchmark"] = dry
        receipt["all_passed"] = bool(dry["passed"])
    else:
        model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
        _require(len(model_keys) >= 1, "No models specified for live-llm mode")
        if args.model_path is not None:
            _require(len(model_keys) == 1, "--model-path requires a single model key")
        per_model: Dict[str, Any] = {}
        all_ok = True
        for mk in model_keys:
            repo_or_path = args.model_path if args.model_path else DEFAULT_MODEL_REPOS[mk]
            l_idx = int(args.layer_idx) if args.layer_idx is not None else int(CANON_LAYERS[mk])
            res = run_live_llm_model(
                model_key=mk,
                model_path_or_repo=repo_or_path,
                layer_idx=l_idx,
                device_str=args.device,
                local_files_only=args.local_files_only,
                seed=args.seed,
            )
            per_model[mk] = res
            all_ok = all_ok and bool(res["evaluation_gates"]["confirmatory_all_gates_passed"])
        receipt["models_evaluated"] = model_keys
        receipt["per_model"] = per_model
        receipt["all_passed"] = bool(all_ok)

    _check_all_finite(receipt)
    verify_zero_path_leaks(receipt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    out_path.write_text(raw, encoding="utf-8")
    dig = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    out_path.with_suffix(out_path.suffix + ".sha256").write_text(f"{dig}  {out_path.name}\n", encoding="utf-8")
    print(f"[ZN-H4 | {args.mode}] ALL_PASSED={receipt['all_passed']} | sha256={dig}")
    return 0 if receipt["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
