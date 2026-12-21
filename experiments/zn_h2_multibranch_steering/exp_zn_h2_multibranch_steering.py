#!/usr/bin/env python3
"""
Experiment ZN-H2 — Single-Injection Multi-Branch (`Brazil vs. Portugal`) &
Counterfactual Known-Attribute External Physics Swap Harness.

Preregistered causal steering & living external-update harness compatible with
`experiments/eval_zero_nn_scaling_steering_gpu.py`:
  - ZERO neural networks in the donor physics core (pure Entity x Relational
    Weighted Amplitude Hankel on `FIT_RELATIONS` + general geopolitical tags —
    STRICTLY EXCLUDING `continent` and `capital` from the donor matrix and from
    Procrustes fitting!).
  - 100% BYTE-IDENTICAL SHARED MULTI-FACT PREFIX through `{subject}` across ALL
    4 branches (`capital`, `language`, `currency`, `continent`), verified at both
    token-ID level and hidden-state level so causal attention at `{subject}` has
    ZERO knowledge of which branch will be queried downstream (true single-injection!).
  - 26 TRAIN countries strictly disjoint from 12 HELD-OUT TEST countries;
    prompt formatting anchors (`Norway`, `Thailand`) excluded from both splits.
  - Test 1 — Single-Injection Multi-Branch:
      * 6 preregistered same-language pairs (12 directed swaps, verified
        `lang_a == lang_b` and differing on `capital`, `currency`, `continent`)
      * 6 preregistered cross-language pairs (12 directed swaps, verified
        strictly `lang_a != lang_b`, pairing the 6 English test countries 1-to-1
        with the 6 non-English test countries!)
      * Compares `zero_nn_physics` vs `oracle_donor_hidden`, fail-closed
        train-only `ctrl_language_centroid`, and `ctrl_haar_random`.
  - Test 2 — Counterfactual Known-Attribute External Swap (strictly behind
    FROZEN Procrustes R in O(D), `0.0` anchor drift, ZERO LLM updates!):
      * Edits ONLY known `FIT_RELATIONS` (`currency` / `language`) inside the
        continent-free donor physics core via supercritical CliffordCLR bond
        dynamics (`r_coord = 3.0`), contrasted explicitly against:
          1. `direct_static_replacement` (matched static attribute replacement
             control — candidly distinguishes external physics-core editing behind
             frozen R from CLR-specific iteration gain!),
          2. `full_entity_swap` (swapping to another country with `cf_val`,
             testing collateral preservation vs. full-entity collateral shift!),
          3. `frozen_dK_zero` (no external update), and
          4. `haar_random` (random orthogonal rotation).
      * Reports BOTH raw target hits AND strict paired `orig_correct -> cf_hit`
        transitions, plus full multi-token continuation log-probabilities and
        word-boundary regex alias matching (zero substring false positives!).

Modes:
  --mode dry-run   : Deterministic pure-NumPy synthetic nonlinear multi-branch
                     donor-decoding verification (0 torch/transformers dependency,
                     bit-exact under `-IB` and `-IBO`, < 1 s).
  --mode live-llm  : Runs directly on local cached HF open LLMs (MPS / CUDA / CPU)
                     or full 5-LLM Colab GPU suite (`llama3_8b`, `qwen25_7b`,
                     `gemma2_9b`, `mistral_7b`, `falcon3_7b`).

Runtime Purity:
  - ZERO bare `assert`s (`-IB` == `-IBO` exact parity), ZERO `MKN-4`, ZERO
    `organ3_inf`, ZERO workstation path leaks in receipts.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_SCRIPT_PATH = Path(__file__).resolve()
_EXP_DIR = _SCRIPT_PATH.parent
_REPO_ROOT = _EXP_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from zero_nn.hankel_realization import (
    sample_haar_orthogonal,
    weighted_amplitude_hankel,
)
from zero_nn.path_hygiene import verify_zero_path_leaks

DEFAULT_DRYRUN_RECEIPT = _EXP_DIR / "receipts" / "zn_h2_dryrun_verification_receipt.json"
DEFAULT_LIVE_RECEIPT = _EXP_DIR / "receipts" / "zn_h2_live_llm_pilot_receipt.json"

BUNDLE_REL_PATHS: Tuple[str, ...] = (
    "zero_nn/hankel_realization.py",
    "experiments/zn_h2_multibranch_steering/exp_zn_h2_multibranch_steering.py",
)

CANON_LAYERS: Dict[str, int] = {
    "llama3_8b": 7,
    "qwen25_7b": 8,
    "gemma2_9b": 12,
    "mistral_7b": 9,
    "falcon3_7b": 6,
}

DEFAULT_MODEL_REPOS: Dict[str, str] = {
    "llama3_8b": "NousResearch/Meta-Llama-3.1-8B",
    "qwen25_7b": "Qwen/Qwen2.5-7B",
    "gemma2_9b": "unsloth/gemma-2-9b",
    "mistral_7b": "mistralai/Mistral-7B-v0.3",
    "falcon3_7b": "tiiuae/Falcon3-7B-Base",
}

FIT_RELATIONS: Tuple[str, ...] = ("capital", "language", "currency")
DONOR_EXPLICIT_RELATIONS: Tuple[str, ...] = ("language", "currency")
HELDOUT_RELATION: str = "continent"
ALL_RELATIONS: Tuple[str, ...] = ("capital", "language", "currency", "continent")

# 100% BYTE-IDENTICAL SHARED MULTI-FACT PREFIX across ALL 4 branches up through `{subject}`!
# Prompt-format anchors (`Norway`, `Thailand`) are STRICTLY excluded from train and test.
# Because every character up to and including `{subject}` is identical across all 4 branches,
# causal transformer hidden states at `{subject}` cannot know which branch comes next!
SHARED_PROMPT_PREFIX: str = (
    "Country facts:\n"
    "Norway: capital Oslo; language Norwegian; currency krone; continent Europe.\n"
    "Thailand: capital Bangkok; language Thai; currency baht; continent Asia.\n"
    "Query subject: {subject}"
)

PROMPT_TEMPLATES: Dict[str, str] = {
    "capital": SHARED_PROMPT_PREFIX + " has the capital city",
    "language": SHARED_PROMPT_PREFIX + " has the official language",
    "currency": SHARED_PROMPT_PREFIX + " uses the currency",
    "continent": SHARED_PROMPT_PREFIX + " is located on the continent",
}

# Exact preregistered 38-country multi-attribute cohort:
#   - 26 TRAIN countries (strictly disjoint from 12 test countries & prompt anchors;
#     every test language appears in train so train-only controls are well-defined!)
#   - 12 TEST countries forming 6 same-language pairs and 6 strictly cross-language pairs.
COUNTRY_COHORT: List[Dict[str, Any]] = [
    # --- 26 TRAIN COUNTRIES ---
    {"name": "France", "split": "train", "capital": "Paris", "language": "French", "currency": "euro", "continent": "Europe", "tags": ["western_europe", "eu", "republic", "north_hemi", "atlantic", "g7"], "aliases": {"capital": ["paris"], "language": ["french"], "currency": ["euro", "eur"], "continent": ["europe"]}},
    {"name": "Italy", "split": "train", "capital": "Rome", "language": "Italian", "currency": "euro", "continent": "Europe", "tags": ["southern_europe", "eu", "north_hemi", "mediterranean", "g7"], "aliases": {"capital": ["rome"], "language": ["italian"], "currency": ["euro", "eur"], "continent": ["europe"]}},
    {"name": "Germany", "split": "train", "capital": "Berlin", "language": "German", "currency": "euro", "continent": "Europe", "tags": ["western_europe", "eu", "republic", "north_hemi", "g7"], "aliases": {"capital": ["berlin"], "language": ["german"], "currency": ["euro", "eur"], "continent": ["europe"]}},
    {"name": "Austria", "split": "train", "capital": "Vienna", "language": "German", "currency": "euro", "continent": "Europe", "tags": ["western_europe", "eu", "north_hemi", "landlocked"], "aliases": {"capital": ["vienna"], "language": ["german"], "currency": ["euro", "eur"], "continent": ["europe"]}},
    {"name": "Japan", "split": "train", "capital": "Tokyo", "language": "Japanese", "currency": "yen", "continent": "Asia", "tags": ["east_asia", "pacific", "island", "north_hemi", "g7", "g20"], "aliases": {"capital": ["tokyo"], "language": ["japanese"], "currency": ["yen", "jpy"], "continent": ["asia"]}},
    {"name": "China", "split": "train", "capital": "Beijing", "language": "Mandarin", "currency": "yuan", "continent": "Asia", "tags": ["east_asia", "pacific", "north_hemi", "brics", "g20"], "aliases": {"capital": ["beijing"], "language": ["mandarin", "chinese"], "currency": ["yuan", "renminbi", "rmb"], "continent": ["asia"]}},
    {"name": "India", "split": "train", "capital": "New Delhi", "language": "Hindi", "currency": "rupee", "continent": "Asia", "tags": ["south_asia", "commonwealth", "north_hemi", "brics", "g20"], "aliases": {"capital": ["new delhi", "delhi"], "language": ["hindi", "english"], "currency": ["rupee", "inr"], "continent": ["asia"]}},
    {"name": "South Korea", "split": "train", "capital": "Seoul", "language": "Korean", "currency": "won", "continent": "Asia", "tags": ["east_asia", "pacific", "north_hemi"], "aliases": {"capital": ["seoul"], "language": ["korean"], "currency": ["won", "krw"], "continent": ["asia"]}},
    {"name": "Russia", "split": "train", "capital": "Moscow", "language": "Russian", "currency": "ruble", "continent": "Europe", "tags": ["eastern_europe", "north_hemi", "brics"], "aliases": {"capital": ["moscow"], "language": ["russian"], "currency": ["ruble", "rouble"], "continent": ["europe", "asia", "eurasia"]}},
    {"name": "Turkey", "split": "train", "capital": "Ankara", "language": "Turkish", "currency": "lira", "continent": "Asia", "tags": ["mena", "mediterranean", "north_hemi"], "aliases": {"capital": ["ankara"], "language": ["turkish"], "currency": ["lira"], "continent": ["asia", "europe"]}},
    {"name": "Poland", "split": "train", "capital": "Warsaw", "language": "Polish", "currency": "zloty", "continent": "Europe", "tags": ["eastern_europe", "eu", "north_hemi"], "aliases": {"capital": ["warsaw"], "language": ["polish"], "currency": ["zloty", "złoty"], "continent": ["europe"]}},
    {"name": "Sweden", "split": "train", "capital": "Stockholm", "language": "Swedish", "currency": "krona", "continent": "Europe", "tags": ["northern_europe", "eu", "arctic", "north_hemi"], "aliases": {"capital": ["stockholm"], "language": ["swedish"], "currency": ["krona", "sek"], "continent": ["europe"]}},
    {"name": "Greece", "split": "train", "capital": "Athens", "language": "Greek", "currency": "euro", "continent": "Europe", "tags": ["southern_europe", "eu", "mediterranean", "north_hemi"], "aliases": {"capital": ["athens"], "language": ["greek"], "currency": ["euro", "eur"], "continent": ["europe"]}},
    {"name": "Argentina", "split": "train", "capital": "Buenos Aires", "language": "Spanish", "currency": "peso", "continent": "South America", "tags": ["latin_america", "south_hemi", "atlantic"], "aliases": {"capital": ["buenos aires"], "language": ["spanish"], "currency": ["peso"], "continent": ["south america"]}},
    {"name": "Chile", "split": "train", "capital": "Santiago", "language": "Spanish", "currency": "peso", "continent": "South America", "tags": ["latin_america", "south_hemi", "pacific"], "aliases": {"capital": ["santiago"], "language": ["spanish"], "currency": ["peso"], "continent": ["south america"]}},
    {"name": "Peru", "split": "train", "capital": "Lima", "language": "Spanish", "currency": "sol", "continent": "South America", "tags": ["latin_america", "south_hemi", "pacific"], "aliases": {"capital": ["lima"], "language": ["spanish"], "currency": ["sol", "nuevo sol"], "continent": ["south america"]}},
    {"name": "Colombia", "split": "train", "capital": "Bogota", "language": "Spanish", "currency": "peso", "continent": "South America", "tags": ["latin_america", "north_hemi", "atlantic", "pacific"], "aliases": {"capital": ["bogota", "bogotá"], "language": ["spanish"], "currency": ["peso"], "continent": ["south america"]}},
    {"name": "Cuba", "split": "train", "capital": "Havana", "language": "Spanish", "currency": "peso", "continent": "North America", "tags": ["latin_america", "caribbean_north", "island", "north_hemi", "atlantic"], "aliases": {"capital": ["havana"], "language": ["spanish"], "currency": ["peso"], "continent": ["north america"]}},
    {"name": "Jamaica", "split": "train", "capital": "Kingston", "language": "English", "currency": "dollar", "continent": "North America", "tags": ["anglosphere", "commonwealth", "caribbean_north", "island", "north_hemi", "atlantic"], "aliases": {"capital": ["kingston"], "language": ["english"], "currency": ["dollar"], "continent": ["north america"]}},
    {"name": "New Zealand", "split": "train", "capital": "Wellington", "language": "English", "currency": "dollar", "continent": "Oceania", "tags": ["anglosphere", "commonwealth", "oceania_rim", "island", "south_hemi", "pacific"], "aliases": {"capital": ["wellington"], "language": ["english"], "currency": ["dollar"], "continent": ["oceania"]}},
    {"name": "Angola", "split": "train", "capital": "Luanda", "language": "Portuguese", "currency": "kwanza", "continent": "Africa", "tags": ["lusophone", "sub_saharan", "south_hemi", "atlantic"], "aliases": {"capital": ["luanda"], "language": ["portuguese"], "currency": ["kwanza"], "continent": ["africa"]}},
    {"name": "Mozambique", "split": "train", "capital": "Maputo", "language": "Portuguese", "currency": "metical", "continent": "Africa", "tags": ["lusophone", "sub_saharan", "commonwealth", "south_hemi"], "aliases": {"capital": ["maputo"], "language": ["portuguese"], "currency": ["metical"], "continent": ["africa"]}},
    {"name": "Morocco", "split": "train", "capital": "Rabat", "language": "Arabic", "currency": "dirham", "continent": "Africa", "tags": ["mena", "north_africa", "mediterranean", "atlantic", "north_hemi"], "aliases": {"capital": ["rabat"], "language": ["arabic"], "currency": ["dirham"], "continent": ["africa"]}},
    {"name": "Jordan", "split": "train", "capital": "Amman", "language": "Arabic", "currency": "dinar", "continent": "Asia", "tags": ["mena", "middle_east", "north_hemi"], "aliases": {"capital": ["amman"], "language": ["arabic"], "currency": ["dinar"], "continent": ["asia"]}},
    {"name": "Lebanon", "split": "train", "capital": "Beirut", "language": "Arabic", "currency": "pound", "continent": "Asia", "tags": ["mena", "middle_east", "mediterranean", "north_hemi"], "aliases": {"capital": ["beirut"], "language": ["arabic"], "currency": ["pound"], "continent": ["asia"]}},
    {"name": "Kenya", "split": "train", "capital": "Nairobi", "language": "Swahili", "currency": "shilling", "continent": "Africa", "tags": ["sub_saharan", "commonwealth", "south_hemi"], "aliases": {"capital": ["nairobi"], "language": ["swahili", "english"], "currency": ["shilling"], "continent": ["africa"]}},
    # --- 12 HELD-OUT TEST COUNTRIES (strictly disjoint from 26 train countries!) ---
    {"name": "Brazil", "split": "test", "capital": "Brasilia", "language": "Portuguese", "currency": "real", "continent": "South America", "tags": ["lusophone", "latin_america", "south_hemi", "atlantic", "brics"], "aliases": {"capital": ["brasilia", "brasília"], "language": ["portuguese"], "currency": ["real", "reais", "brl"], "continent": ["south america"]}},
    {"name": "Portugal", "split": "test", "capital": "Lisbon", "language": "Portuguese", "currency": "euro", "continent": "Europe", "tags": ["lusophone", "southern_europe", "eu", "north_hemi", "atlantic"], "aliases": {"capital": ["lisbon", "lisboa"], "language": ["portuguese"], "currency": ["euro", "eur"], "continent": ["europe"]}},
    {"name": "Mexico", "split": "test", "capital": "Mexico City", "language": "Spanish", "currency": "peso", "continent": "North America", "tags": ["latin_america", "caribbean_north", "north_hemi", "atlantic", "pacific"], "aliases": {"capital": ["mexico city"], "language": ["spanish"], "currency": ["peso", "mxn"], "continent": ["north america"]}},
    {"name": "Spain", "split": "test", "capital": "Madrid", "language": "Spanish", "currency": "euro", "continent": "Europe", "tags": ["southern_europe", "eu", "mediterranean", "north_hemi", "atlantic"], "aliases": {"capital": ["madrid"], "language": ["spanish"], "currency": ["euro", "eur"], "continent": ["europe"]}},
    {"name": "United States", "split": "test", "capital": "Washington", "language": "English", "currency": "dollar", "continent": "North America", "tags": ["anglosphere", "caribbean_north", "republic", "north_hemi", "atlantic", "pacific", "g7"], "aliases": {"capital": ["washington"], "language": ["english"], "currency": ["dollar", "usd", "us dollar"], "continent": ["north america"]}},
    {"name": "United Kingdom", "split": "test", "capital": "London", "language": "English", "currency": "pound", "continent": "Europe", "tags": ["anglosphere", "western_europe", "island", "north_hemi", "atlantic", "g7"], "aliases": {"capital": ["london"], "language": ["english"], "currency": ["pound", "sterling", "gbp"], "continent": ["europe"]}},
    {"name": "Australia", "split": "test", "capital": "Canberra", "language": "English", "currency": "dollar", "continent": "Oceania", "tags": ["anglosphere", "commonwealth", "oceania_rim", "island", "south_hemi", "pacific", "g20"], "aliases": {"capital": ["canberra"], "language": ["english"], "currency": ["dollar", "australian dollar", "aud"], "continent": ["oceania", "australia"]}},
    {"name": "Ireland", "split": "test", "capital": "Dublin", "language": "English", "currency": "euro", "continent": "Europe", "tags": ["anglosphere", "western_europe", "eu", "island", "north_hemi", "atlantic"], "aliases": {"capital": ["dublin"], "language": ["english", "irish"], "currency": ["euro", "eur"], "continent": ["europe"]}},
    {"name": "Egypt", "split": "test", "capital": "Cairo", "language": "Arabic", "currency": "pound", "continent": "Africa", "tags": ["mena", "north_africa", "mediterranean", "north_hemi", "brics"], "aliases": {"capital": ["cairo"], "language": ["arabic"], "currency": ["pound", "egyptian pound"], "continent": ["africa"]}},
    {"name": "Saudi Arabia", "split": "test", "capital": "Riyadh", "language": "Arabic", "currency": "riyal", "continent": "Asia", "tags": ["mena", "middle_east", "north_hemi"], "aliases": {"capital": ["riyadh"], "language": ["arabic"], "currency": ["riyal", "sar"], "continent": ["asia"]}},
    {"name": "Canada", "split": "test", "capital": "Ottawa", "language": "English", "currency": "dollar", "continent": "North America", "tags": ["anglosphere", "commonwealth", "caribbean_north", "arctic", "north_hemi", "atlantic", "pacific", "g7"], "aliases": {"capital": ["ottawa"], "language": ["english", "french"], "currency": ["dollar", "canadian dollar", "cad"], "continent": ["north america"]}},
    {"name": "Nigeria", "split": "test", "capital": "Abuja", "language": "English", "currency": "naira", "continent": "Africa", "tags": ["sub_saharan", "commonwealth", "north_hemi", "atlantic"], "aliases": {"capital": ["abuja"], "language": ["english"], "currency": ["naira", "ngn"], "continent": ["africa"]}},
]

# 6 preregistered same-language pairs (verified lang_a == lang_b, differing on capital/currency/continent)
SAME_LANG_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("Brazil", "Portugal"),
    ("Mexico", "Spain"),
    ("United States", "United Kingdom"),
    ("Australia", "Ireland"),
    ("Egypt", "Saudi Arabia"),
    ("Canada", "Nigeria"),
)

# 6 preregistered strictly cross-language pairs (verified lang_a != lang_b;
# 1-to-1 matching of the 6 English test countries against the 6 non-English test countries!)
CROSS_LANG_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("Brazil", "United States"),
    ("Portugal", "United Kingdom"),
    ("Mexico", "Australia"),
    ("Spain", "Ireland"),
    ("Egypt", "Canada"),
    ("Saudi Arabia", "Nigeria"),
)

# Preregistered counterfactual external known-attribute swaps strictly on FIT_RELATIONS
# (`currency` / `language` — both present in the continent-free donor physics core!).
# Each entry also names a matched `full_swap_peer` (a country carrying `cf_val`) to test
# targeted attribute editing vs. full-entity swap collateral damage!
COUNTERFACTUAL_SWAPS: Tuple[Dict[str, str], ...] = (
    {"entity": "Brazil", "target_rel": "currency", "orig_val": "real", "cf_val": "euro", "full_swap_peer": "Portugal"},
    {"entity": "Portugal", "target_rel": "currency", "orig_val": "euro", "cf_val": "dollar", "full_swap_peer": "United States"},
    {"entity": "Mexico", "target_rel": "currency", "orig_val": "peso", "cf_val": "euro", "full_swap_peer": "Spain"},
    {"entity": "United Kingdom", "target_rel": "currency", "orig_val": "pound", "cf_val": "euro", "full_swap_peer": "Ireland"},
    {"entity": "Egypt", "target_rel": "currency", "orig_val": "pound", "cf_val": "dollar", "full_swap_peer": "Canada"},
    {"entity": "Brazil", "target_rel": "language", "orig_val": "Portuguese", "cf_val": "Spanish", "full_swap_peer": "Mexico"},
    {"entity": "Portugal", "target_rel": "language", "orig_val": "Portuguese", "cf_val": "French", "full_swap_peer": "France"},
    {"entity": "Australia", "target_rel": "language", "orig_val": "English", "cf_val": "Japanese", "full_swap_peer": "Japan"},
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
        head = subprocess.check_output(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(_REPO_ROOT), "status", "--porcelain"],
                text=True,
            ).strip()
        )
        branch = subprocess.check_output(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
            text=True,
        ).strip()
        return {"head": head, "branch": branch, "dirty": dirty}
    except Exception:
        return {"head": "unknown", "branch": "unknown", "dirty": True}


def _norm_rows(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)


def _norm_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    return arr / max(float(np.linalg.norm(arr)), 1e-12)


def validate_cohort_and_pairs() -> None:
    """Fail-closed programmatic integrity check on splits, prompt anchors, and pair sets."""
    names = [e["name"] for e in COUNTRY_COHORT]
    _require(len(names) == len(set(names)), "Duplicate country in cohort")
    _require("Norway" not in names and "Thailand" not in names, "Prompt anchors must be excluded from cohort")
    by_name = {e["name"]: e for e in COUNTRY_COHORT}
    train_names = {e["name"] for e in COUNTRY_COHORT if e["split"] == "train"}
    test_names = {e["name"] for e in COUNTRY_COHORT if e["split"] == "test"}
    _require(len(train_names) == 26 and len(test_names) == 12, "Expected 26 train / 12 test countries")
    _require(train_names.isdisjoint(test_names), "Train and test splits overlap")

    # Verify byte-identical prompt prefix through `{subject}` across all 4 branches!
    for rel in ALL_RELATIONS:
        tmpl = PROMPT_TEMPLATES[rel]
        _require(tmpl.startswith(SHARED_PROMPT_PREFIX), f"Prompt for {rel} breaks shared prefix before subject")

    # Verify SAME_LANG_PAIRS share language & differ on capital, currency, continent
    for a, b in SAME_LANG_PAIRS:
        _require(a in test_names and b in test_names, f"Same-lang pair ({a}, {b}) not in test split")
        ea, eb = by_name[a], by_name[b]
        _require(ea["language"].lower() == eb["language"].lower(), f"Same-lang pair ({a}, {b}) differs in language")
        for rel in ("capital", "currency", "continent"):
            _require(ea[rel].lower() != eb[rel].lower(), f"Same-lang pair ({a}, {b}) collides on {rel}")

    # Verify CROSS_LANG_PAIRS are strictly language-disjoint and cover all 12 test countries once
    seen_cross: set[str] = set()
    for a, b in CROSS_LANG_PAIRS:
        _require(a in test_names and b in test_names, f"Cross-lang pair ({a}, {b}) not in test split")
        ea, eb = by_name[a], by_name[b]
        _require(ea["language"].lower() != eb["language"].lower(), f"Cross-lang pair ({a}, {b}) shares language!")
        seen_cross.add(a)
        seen_cross.add(b)
    _require(seen_cross == test_names, "Cross-lang pairs must form a 1-to-1 matching over all 12 test countries")


# --------------------------------------------------------------------------- #
# Pure-Physics Living Entity x Relational Hankel Core (0 NNs, 0 Continent!)
# --------------------------------------------------------------------------- #


@dataclass
class LivingEntityAttributeHankelCore:
    """
    Pure-physics Living ZeroNN Entity x Relational Amplitude Hankel Core:
      - STRICTLY EXCLUDES `continent` (HELDOUT_RELATION) AND `capital` from the
        donor feature basis! Uses ONLY `DONOR_EXPLICIT_RELATIONS` (`language`,
        `currency`) + general geopolitical/structural `tags`.
      - Fits the future Schmidt basis V_r strictly on the 26 TRAIN anchor entities,
        then settles held-out test entities and counterfactual living updates
        against the FROZEN anchor bath with EXACT 0.0 anchor drift!
    """

    entities: List[Dict[str, Any]]
    feature_index: Dict[Tuple[str, str], int]
    feature_names: List[Tuple[str, str]]
    train_idx: List[int]
    test_idx: List[int]
    name_to_idx: Dict[str, int]
    H_train_amp: np.ndarray
    Vr_basis: np.ndarray            # (n_feat, D_eff) orthonormal future Schmidt basis
    Z_anchors_train: np.ndarray     # (n_train, D_eff) FROZEN unit-sphere train coordinates
    Z_all: np.ndarray               # (n_total, D_eff) unit-sphere coordinates (anchors + settled test)
    entanglement_s2: float
    entanglement_pr: float
    entanglement_residual: float
    dim_eff: int
    W_bonds: np.ndarray
    donor_continent_excluded: bool = True

    @classmethod
    def build(cls, cohort: Sequence[Dict[str, Any]], dim_max: int = 25) -> "LivingEntityAttributeHankelCore":
        validate_cohort_and_pairs()
        entities = list(cohort)
        train_idx = [i for i, e in enumerate(entities) if e["split"] == "train"]
        test_idx = [i for i, e in enumerate(entities) if e["split"] == "test"]
        name_to_idx = {e["name"]: i for i, e in enumerate(entities)}

        # Strictly build donor feature vocabulary WITHOUT `continent` or `capital`!
        feat_set: List[Tuple[str, str]] = []
        seen: set[Tuple[str, str]] = set()
        for rel in DONOR_EXPLICIT_RELATIONS:
            for e in entities:
                key = (rel, str(e[rel]).strip().lower())
                if key not in seen:
                    seen.add(key)
                    feat_set.append(key)
        for e in entities:
            for tg in e.get("tags", []):
                key = ("tag", str(tg).strip().lower())
                if key not in seen:
                    seen.add(key)
                    feat_set.append(key)

        _require(all(r != HELDOUT_RELATION and r != "capital" for r, _ in feat_set),
                 "Held-out relation or capital leaked into donor feature vocabulary")

        feature_index = {k: j for j, k in enumerate(feat_set)}
        n_ent = len(entities)
        n_feat = len(feat_set)

        # Relational coupling bond strengths W_bonds[e, feat] >= 0 summing to 1.0 per entity:
        # 1/3 language + 1/3 currency + 1/3 distributed evenly across structural tags.
        W_bonds = np.zeros((n_ent, n_feat), dtype=np.float64)
        for i, e in enumerate(entities):
            for rel in DONOR_EXPLICIT_RELATIONS:
                j = feature_index[(rel, str(e[rel]).strip().lower())]
                W_bonds[i, j] = 1.0 / 3.0
            tgs = e.get("tags", [])
            _require(len(tgs) > 0, f"Missing structural tags for {e['name']}")
            wt = (1.0 / 3.0) / float(len(tgs))
            for tg in tgs:
                W_bonds[i, feature_index[("tag", str(tg).strip().lower())]] = wt

        # Fit Schmidt future basis V_r STRICTLY on the 26 TRAIN anchor entities!
        p_tr = np.full(len(train_idx), 1.0 / float(len(train_idx)), dtype=np.float64)
        P_tr = W_bonds[train_idx]
        amp_tr = weighted_amplitude_hankel(p_tr, P_tr)
        _, s, Vt = np.linalg.svd(amp_tr.H_amp, full_matrices=False)
        keep = s > 1e-12
        d_eff = min(int(dim_max), int(np.sum(keep)))
        _require(d_eff >= 4, "Amplitude Hankel rank too low")
        Vr = Vt[:d_eff, :].T  # (n_feat, d_eff)

        Psi_all = np.sqrt(np.maximum(W_bonds, 0.0))
        Z_all = _norm_rows(Psi_all @ Vr)
        Z_anchors_train = Z_all[train_idx].copy()

        return cls(
            entities=entities,
            feature_index=feature_index,
            feature_names=feat_set,
            train_idx=train_idx,
            test_idx=test_idx,
            name_to_idx=name_to_idx,
            H_train_amp=amp_tr.H_amp,
            Vr_basis=Vr,
            Z_anchors_train=Z_anchors_train,
            Z_all=Z_all,
            entanglement_s2=float(amp_tr.s2_past),
            entanglement_pr=float(amp_tr.pr),
            entanglement_residual=float(amp_tr.max_identity_residual),
            dim_eff=d_eff,
            W_bonds=W_bonds,
            donor_continent_excluded=True,
        )

    def counterfactual_external_edits(
        self,
        entity_name: str,
        target_rel: str,
        cf_val: str,
        eta_clr: float = 0.65,
        r_coord: float = 3.0,
        n_clr_ticks: int = 28,
    ) -> Dict[str, Any]:
        """
        External physics-core counterfactual editing behind a FROZEN anchor bath (`0.0` drift!):
        Returns BOTH:
          1. `z_cf_clr`: iterative supercritical CliffordCLR bond update
             `dk = eta * (c * tanh(k) - 2*k / r_coord)` (`r_coord = 3.0 > 2`; old bond
             receives `c = 0` and melts cleanly; new bond seeded at small `k_seed` with
             `c = 1` grows toward the crystal equilibrium, then normalized to the branch
             simplex weight while keeping all other bonds untouched).
          2. `z_cf_direct`: matched direct static attribute replacement (`w[j_old]=0`,
             `w[j_new]=w_old`) as an explicit candid baseline control!
        """
        _require(target_rel in DONOR_EXPLICIT_RELATIONS,
                 f"Counterfactual edit target_rel={target_rel!r} must be in {DONOR_EXPLICIT_RELATIONS}")
        idx = self.name_to_idx[entity_name]
        w_orig = self.W_bonds[idx].copy()
        orig_key = (target_rel, str(self.entities[idx][target_rel]).strip().lower())
        cf_key = (target_rel, cf_val.strip().lower())
        _require(orig_key in self.feature_index and cf_key in self.feature_index,
                 f"Unknown attribute key: {orig_key} -> {cf_key}")
        j_old = self.feature_index[orig_key]
        j_new = self.feature_index[cf_key]

        # 1) Supercritical CliffordCLR bond relaxation (r_coord = 3.0 -> k* = 1.2878 at c=1)
        k_star = 1.2878
        branch_mass = float(w_orig[j_old])
        # Map dimensionless bond strength k in [0, k_star] <-> simplex weight (k / k_star) * branch_mass
        k_old = k_star
        k_new = 0.08 * k_star  # small live perturbation seed on counterfactual bond
        dk_total = 0.0
        for _ in range(n_clr_ticks):
            dk_old = eta_clr * (0.0 * math.tanh(k_old) - (2.0 * k_old) / r_coord)
            dk_new = eta_clr * (1.0 * math.tanh(k_new) - (2.0 * k_new) / r_coord)
            k_old_next = max(0.0, k_old + dk_old)
            k_new_next = max(0.0, k_new + dk_new)
            dk_total += abs(k_old_next - k_old) + abs(k_new_next - k_new)
            k_old, k_new = k_old_next, k_new_next

        w_clr = w_orig.copy()
        w_clr[j_old] = branch_mass * (k_old / k_star)
        w_clr[j_new] = branch_mass * (k_new / k_star)
        w_clr = w_clr / max(float(np.sum(w_clr)), 1e-12)
        z_cf_clr = _norm_vec(np.sqrt(np.maximum(w_clr, 0.0)) @ self.Vr_basis)

        # 2) Direct static attribute replacement control (exact one-shot swap)
        w_direct = w_orig.copy()
        w_direct[j_old] = 0.0
        w_direct[j_new] = branch_mass
        w_direct = w_direct / max(float(np.sum(w_direct)), 1e-12)
        z_cf_direct = _norm_vec(np.sqrt(np.maximum(w_direct, 0.0)) @ self.Vr_basis)

        z_orig = self.Z_all[idx].copy()
        anchor_drift = float(np.linalg.norm(self.Z_anchors_train - self.Z_all[self.train_idx], ord="fro"))
        _require(anchor_drift == 0.0, f"Frozen anchor bath drifted ({anchor_drift})")

        return {
            "entity": entity_name,
            "target_rel": target_rel,
            "orig_val": str(self.entities[idx][target_rel]),
            "cf_val": cf_val,
            "z_orig": z_orig,
            "z_cf_clr": z_cf_clr,
            "z_cf_direct": z_cf_direct,
            "dk_bond_norm": float(dk_total),
            "cos_clr_direct": float(z_cf_clr @ z_cf_direct),
            "cos_orig_clr": float(z_orig @ z_cf_clr),
            "anchor_drift": anchor_drift,
        }


# --------------------------------------------------------------------------- #
# Rigid Orthogonal Procrustes Map (Centered Unit-Shell, Matching E6/Scaling)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RigidCenteredShellMap:
    """Train-only rigid orthogonal Procrustes map Z -> H in centered unit-shell mode."""

    z_mu: np.ndarray
    h_mu: np.ndarray
    Pz: np.ndarray
    Ph: np.ndarray
    R: np.ndarray
    r_shell: float
    d_eff: int
    orth_err: float

    @classmethod
    def fit(cls, Z_tr: np.ndarray, H_tr: np.ndarray, d_proj: int) -> "RigidCenteredShellMap":
        Z64 = np.asarray(Z_tr, dtype=np.float64)
        H64 = np.asarray(H_tr, dtype=np.float64)
        n_tr = Z64.shape[0]
        d_eff = min(int(d_proj), Z64.shape[1], H64.shape[1], n_tr - 1)
        _require(d_eff >= 2, f"Insufficient effective dimension d_eff={d_eff}")

        z_mu = Z64.mean(axis=0, keepdims=True)
        h_mu = H64.mean(axis=0, keepdims=True)
        _, _, Vt_z = np.linalg.svd(Z64 - z_mu, full_matrices=False)
        _, _, Vt_h = np.linalg.svd(H64 - h_mu, full_matrices=False)
        Pz = Vt_z[:d_eff].T
        Ph = Vt_h[:d_eff].T

        Zp = _norm_rows((Z64 - z_mu) @ Pz)
        Hp = _norm_rows((H64 - h_mu) @ Ph)
        U, _, Vt = np.linalg.svd(Zp.T @ Hp, full_matrices=False)
        R = U @ Vt
        orth_err = float(np.linalg.norm(R.T @ R - np.eye(d_eff), ord="fro"))
        r_shell = float(np.mean(np.linalg.norm(H64 - h_mu, axis=1)))
        return cls(
            z_mu=z_mu,
            h_mu=h_mu,
            Pz=Pz,
            Ph=Ph,
            R=R,
            r_shell=r_shell,
            d_eff=d_eff,
            orth_err=orth_err,
        )

    def transform_centered_shell(self, Z: np.ndarray, R_override: Optional[np.ndarray] = None) -> np.ndarray:
        Z64 = np.atleast_2d(np.asarray(Z, dtype=np.float64))
        R_use = self.R if R_override is None else R_override
        Zp = _norm_rows((Z64 - self.z_mu) @ self.Pz)
        H_dir = (Zp @ R_use) @ self.Ph.T
        H_dir = _norm_rows(H_dir)
        return self.h_mu + self.r_shell * H_dir


def _build_language_class_centroid_Z(core: LivingEntityAttributeHankelCore) -> np.ndarray:
    """
    Fail-closed train-only language-class quantizer: averages ONLY training countries
    sharing a language. Fails closed if any test language lacks training support.
    """
    Z_all = core.Z_all.copy()
    by_lang: Dict[str, List[np.ndarray]] = {}
    for i in core.train_idx:
        lang = str(core.entities[i]["language"]).strip().lower()
        by_lang.setdefault(lang, []).append(Z_all[i])
    lang_cent = {k: _norm_vec(np.mean(vs, axis=0)) for k, vs in by_lang.items()}
    out = np.zeros_like(Z_all)
    for i, e in enumerate(core.entities):
        lang = str(e["language"]).strip().lower()
        _require(lang in lang_cent, f"Language {lang!r} has no training support for fail-closed quantizer")
        out[i] = lang_cent[lang]
    return out


# --------------------------------------------------------------------------- #
# Mode 1: Pure-NumPy Synthetic Multi-Branch Donor-Decoding Verification
# --------------------------------------------------------------------------- #


def run_dryrun_verification(seed: int = 20261221) -> Dict[str, Any]:
    """
    Synthetic multi-branch donor-decoding & counterfactual-editing verification
    (unknown Q_star in O(d_amb) with det = -1; mild base-residual carryover so
    same-language and cross-language suites behave distinctly).

    Note on held-out `continent`:
      The donor core (`core`) contains ZERO `continent` columns (`donor_continent_excluded=True`).
      The synthetic recipient's native hidden state `H_native` encodes the full world
      (including its own native `continent` axis so `recipient_baseline_recall == 1.0`),
      while the rigid orthogonal Procrustes map `R` is fitted strictly on the 26 TRAIN
      countries `(Z_tr, H_tr)`. On held-out TEST countries, `zero_nn_physics` can only
      decode `continent` via cross-attribute manifold geometry discovered on train!
    """
    rng = np.random.default_rng(seed)
    core = LivingEntityAttributeHankelCore.build(COUNTRY_COHORT, dim_max=25)
    n_ent = len(core.entities)
    n_donor = len(core.feature_names)

    # Recipient's native world includes held-out `continent` (STRICTLY absent from donor `core`!)
    cont_vals = sorted(set(str(e["continent"]).strip().lower() for e in core.entities))
    cont_idx_map = {c: j for j, c in enumerate(cont_vals)}
    n_cont = len(cont_vals)
    n_world = n_donor + n_cont
    W_world = np.zeros((n_ent, n_world), dtype=np.float64)
    W_world[:, :n_donor] = 0.75 * core.W_bonds
    for i, e in enumerate(core.entities):
        W_world[i, n_donor + cont_idx_map[str(e["continent"]).strip().lower()]] = 0.25

    d_amb = max(96, n_world + 16)
    Q_full = sample_haar_orthogonal(d_amb, rng, det=-1)
    _require(n_world <= d_amb, f"Need d_amb >= n_world ({n_world})")
    E_world = Q_full[:, :n_world]

    # Recipient's native internal entity hidden state H_native[e] (mildly nonlinear + shell offset)
    h_offset = 0.25 * rng.standard_normal((1, d_amb))
    Psi_world = np.sqrt(W_world)
    H_lin = Psi_world @ E_world.T
    H_native = h_offset + 3.0 * _norm_rows(H_lin + 0.06 * np.tanh(H_lin))

    # Branch readout heads in the recipient's ambient hidden space:
    #   - `language`, `currency`, `continent`: orthonormal recipient axes E_world[:, cols].
    #   - `capital`: nearest entity identity prototype in recipient space.
    explicit_rel_cols: Dict[str, List[int]] = {"language": [], "currency": []}
    explicit_rel_vals: Dict[str, List[str]] = {"language": [], "currency": []}
    for j, (r, v) in enumerate(core.feature_names):
        if r in explicit_rel_cols:
            explicit_rel_cols[r].append(j)
            explicit_rel_vals[r].append(v)
    cont_cols = list(range(n_donor, n_donor + n_cont))

    H_centered_unit = _norm_rows(H_native - h_offset)
    cap_names = [str(e["capital"]).strip().lower() for e in core.entities]

    def _query_branch(h_vec: np.ndarray, rel: str, beta: float = 14.0) -> Tuple[str, Dict[str, float]]:
        h_c = _norm_vec(h_vec.reshape(-1) - h_offset.reshape(-1))
        if rel == "capital":
            logits = beta * (H_centered_unit @ h_c)
            vals = cap_names
        elif rel == "continent":
            logits = beta * (E_world[:, cont_cols].T @ h_c)
            vals = cont_vals
        else:
            cols = explicit_rel_cols[rel]
            vals = explicit_rel_vals[rel]
            logits = beta * (E_world[:, cols].T @ h_c)
        logits = logits - float(np.max(logits))
        probs = np.exp(logits)
        probs = probs / float(np.sum(probs))
        best_val = vals[int(np.argmax(probs))]
        return best_val, {vals[k]: float(probs[k]) for k in range(len(vals))}

    # Fit ONE rigid orthogonal Procrustes map STRICTLY on the 26 TRAIN countries!
    tr_idx = core.train_idx
    mp = RigidCenteredShellMap.fit(core.Z_all[tr_idx], H_native[tr_idx], d_proj=core.dim_eff)
    R_haar = sample_haar_orthogonal(mp.d_eff, rng, det=+1)
    Z_lang_ctrl = _build_language_class_centroid_Z(core)

    base_recall_hits = 0
    for ti in core.test_idx:
        e = core.entities[ti]
        for rel in ALL_RELATIONS:
            pred, _ = _query_branch(H_native[ti], rel)
            if pred == str(e[rel]).strip().lower():
                base_recall_hits += 1
    base_recall_rate = float(base_recall_hits / float(len(core.test_idx) * len(ALL_RELATIONS)))

    # Mild base-residual carryover (simulating downstream base-prompt residual stream influence)
    lam_base = 0.15

    def _eval_swap_suite(pairs: Sequence[Tuple[str, str]], arm_mode: str) -> Dict[str, Any]:
        directed = [(a, b) for a, b in pairs] + [(b, a) for a, b in pairs]
        branch_hits = {r: 0 for r in ALL_RELATIONS}
        simultaneous_all4 = 0
        simultaneous_diff = 0
        details: List[Dict[str, Any]] = []

        for base_name, donor_name in directed:
            bi = core.name_to_idx[base_name]
            di = core.name_to_idx[donor_name]
            base_e = core.entities[bi]
            donor_e = core.entities[di]

            if arm_mode == "zero_nn_physics":
                h_raw = mp.transform_centered_shell(core.Z_all[di])[0]
            elif arm_mode == "oracle_donor_hidden":
                h_raw = H_native[di]
            elif arm_mode == "ctrl_language_centroid":
                h_raw = mp.transform_centered_shell(Z_lang_ctrl[di])[0]
            elif arm_mode == "ctrl_haar_random":
                h_raw = mp.transform_centered_shell(core.Z_all[di], R_override=R_haar)[0]
            else:
                raise ValueError(f"Unknown arm_mode: {arm_mode}")

            # Mix injected vector with mild base-entity residual stream carryover
            h_eff = (1.0 - lam_base) * h_raw + lam_base * H_native[bi]

            ok_all4 = True
            ok_diff = True
            per_branch_rec: Dict[str, Any] = {}
            for rel in ALL_RELATIONS:
                pred, probs = _query_branch(h_eff, rel)
                want = str(donor_e[rel]).strip().lower()
                orig = str(base_e[rel]).strip().lower()
                hit = (pred == want)
                branch_hits[rel] += int(hit)
                if not hit:
                    ok_all4 = False
                    if want != orig:
                        ok_diff = False
                per_branch_rec[rel] = {
                    "orig": orig,
                    "want": want,
                    "pred": pred,
                    "hit": bool(hit),
                    "p_want": float(probs.get(want, 0.0)),
                }
            simultaneous_all4 += int(ok_all4)
            simultaneous_diff += int(ok_diff)
            details.append({"base": base_name, "donor": donor_name, "all4_hit": bool(ok_all4), "branches": per_branch_rec})

        n_swaps = len(directed)
        return {
            "n_swaps": n_swaps,
            "per_branch_acc": {r: float(branch_hits[r] / max(n_swaps, 1)) for r in ALL_RELATIONS},
            "simultaneous_all4_acc": float(simultaneous_all4 / max(n_swaps, 1)),
            "simultaneous_differing_branches_acc": float(simultaneous_diff / max(n_swaps, 1)),
            "sample_first_pair": details[0] if details else {},
        }

    test1_same_lang = {
        arm: _eval_swap_suite(SAME_LANG_PAIRS, arm)
        for arm in ("zero_nn_physics", "oracle_donor_hidden", "ctrl_language_centroid", "ctrl_haar_random")
    }
    test1_cross_lang = {
        arm: _eval_swap_suite(CROSS_LANG_PAIRS, arm)
        for arm in ("zero_nn_physics", "oracle_donor_hidden", "ctrl_language_centroid", "ctrl_haar_random")
    }

    # --- TEST 2: Counterfactual Known-Attribute External Swap + Direct-Static & Full-Swap Controls ---
    cf_rows: List[Dict[str, Any]] = []
    for spec in COUNTERFACTUAL_SWAPS:
        ent = spec["entity"]
        t_rel = spec["target_rel"]
        cf_val = spec["cf_val"].strip().lower()
        orig_val = spec["orig_val"].strip().lower()
        peer_idx = core.name_to_idx[spec["full_swap_peer"]]
        bi = core.name_to_idx[ent]

        upd = core.counterfactual_external_edits(ent, t_rel, cf_val)
        h_frz = (1.0 - lam_base) * mp.transform_centered_shell(upd["z_orig"])[0] + lam_base * H_native[bi]
        h_clr = (1.0 - lam_base) * mp.transform_centered_shell(upd["z_cf_clr"])[0] + lam_base * H_native[bi]
        h_dir = (1.0 - lam_base) * mp.transform_centered_shell(upd["z_cf_direct"])[0] + lam_base * H_native[bi]
        h_full = (1.0 - lam_base) * mp.transform_centered_shell(core.Z_all[peer_idx])[0] + lam_base * H_native[bi]
        h_haar = (1.0 - lam_base) * mp.transform_centered_shell(upd["z_cf_clr"], R_override=R_haar)[0] + lam_base * H_native[bi]

        pred_frz, p_frz = _query_branch(h_frz, t_rel)
        pred_clr, p_clr = _query_branch(h_clr, t_rel)
        pred_dir, p_dir = _query_branch(h_dir, t_rel)
        pred_full, p_full = _query_branch(h_full, t_rel)
        pred_hr, p_hr = _query_branch(h_haar, t_rel)

        def _log_margin(pmap: Dict[str, float]) -> float:
            return math.log(max(pmap.get(cf_val, 1e-12), 1e-12)) - math.log(max(pmap.get(orig_val, 1e-12), 1e-12))

        e_rec = core.entities[bi]
        collat_rels = [r for r in ALL_RELATIONS if r != t_rel]
        collat_shared_rels = [r for r in ("language", "currency", "continent") if r != t_rel]

        def _collat(h_vec: np.ndarray) -> Tuple[float, float]:
            tot_h = 0
            sh_h = 0
            for r in collat_rels:
                want_o = str(e_rec[r]).strip().lower()
                pr, _ = _query_branch(h_vec, r)
                hit = int(pr == want_o)
                tot_h += hit
                if r in collat_shared_rels:
                    sh_h += hit
            return float(tot_h / float(len(collat_rels))), float(sh_h / float(len(collat_shared_rels)))

        col_clr, sh_clr = _collat(h_clr)
        col_dir, sh_dir = _collat(h_dir)
        col_full, sh_full = _collat(h_full)
        col_hr, sh_hr = _collat(h_haar)

        orig_was_correct = (pred_frz == orig_val)
        cf_rows.append(
            {
                "entity": ent,
                "target_rel": t_rel,
                "orig_val": orig_val,
                "cf_val": cf_val,
                "full_swap_peer": spec["full_swap_peer"],
                "dk_bond_norm": float(upd["dk_bond_norm"]),
                "cos_clr_direct": float(upd["cos_clr_direct"]),
                "anchor_drift": float(upd["anchor_drift"]),
                "frozen_orig_correct": bool(orig_was_correct),
                "frozen_target_hit": bool(pred_frz == cf_val),
                "clr_target_hit": bool(pred_clr == cf_val),
                "clr_paired_orig_to_cf_flip": bool(orig_was_correct and pred_clr == cf_val),
                "direct_static_target_hit": bool(pred_dir == cf_val),
                "full_swap_target_hit": bool(pred_full == cf_val),
                "haar_target_hit": bool(pred_hr == cf_val),
                "clr_margin_lift_vs_frozen": float(_log_margin(p_clr) - _log_margin(p_frz)),
                "direct_margin_lift_vs_frozen": float(_log_margin(p_dir) - _log_margin(p_frz)),
                "clr_collateral_retention": col_clr,
                "direct_collateral_retention": col_dir,
                "full_swap_collateral_retention": col_full,
                "haar_collateral_retention": col_hr,
                "clr_shared_collateral_retention": sh_clr,
                "direct_shared_collateral_retention": sh_dir,
                "full_swap_shared_collateral_retention": sh_full,
                "haar_shared_collateral_retention": sh_hr,
            }
        )

    cf_summary = {
        "scope_note": "Tests external physics-core attribute editing behind frozen R in O(D) against direct-static, full-entity-swap, frozen, and Haar controls.",
        "n_counterfactuals": len(cf_rows),
        "mean_dk_bond_norm": float(np.mean([r["dk_bond_norm"] for r in cf_rows])),
        "mean_cos_clr_direct": float(np.mean([r["cos_clr_direct"] for r in cf_rows])),
        "max_anchor_drift": float(max(r["anchor_drift"] for r in cf_rows)),
        "frozen_orig_correct_rate": float(np.mean([r["frozen_orig_correct"] for r in cf_rows])),
        "frozen_target_flip_acc": float(np.mean([r["frozen_target_hit"] for r in cf_rows])),
        "clr_target_flip_acc": float(np.mean([r["clr_target_hit"] for r in cf_rows])),
        "clr_paired_orig_to_cf_rate": float(np.mean([r["clr_paired_orig_to_cf_flip"] for r in cf_rows])),
        "direct_static_target_flip_acc": float(np.mean([r["direct_static_target_hit"] for r in cf_rows])),
        "full_swap_target_flip_acc": float(np.mean([r["full_swap_target_hit"] for r in cf_rows])),
        "haar_target_flip_acc": float(np.mean([r["haar_target_hit"] for r in cf_rows])),
        "mean_clr_margin_lift_vs_frozen": float(np.mean([r["clr_margin_lift_vs_frozen"] for r in cf_rows])),
        "mean_direct_margin_lift_vs_frozen": float(np.mean([r["direct_margin_lift_vs_frozen"] for r in cf_rows])),
        "mean_clr_collateral_retention": float(np.mean([r["clr_collateral_retention"] for r in cf_rows])),
        "mean_direct_collateral_retention": float(np.mean([r["direct_collateral_retention"] for r in cf_rows])),
        "mean_full_swap_collateral_retention": float(np.mean([r["full_swap_collateral_retention"] for r in cf_rows])),
        "mean_haar_collateral_retention": float(np.mean([r["haar_collateral_retention"] for r in cf_rows])),
        "mean_clr_shared_collateral_retention": float(np.mean([r["clr_shared_collateral_retention"] for r in cf_rows])),
        "mean_full_swap_shared_collateral_retention": float(np.mean([r["full_swap_shared_collateral_retention"] for r in cf_rows])),
    }

    bp_hit = bool(test1_same_lang["zero_nn_physics"]["sample_first_pair"].get("all4_hit", False))
    passed = (
        core.donor_continent_excluded
        and base_recall_rate == 1.0
        and mp.orth_err <= 1e-12
        and core.entanglement_residual <= 1e-13
        and bp_hit
        and test1_same_lang["zero_nn_physics"]["per_branch_acc"]["continent"] >= 0.50
        and test1_same_lang["zero_nn_physics"]["per_branch_acc"]["continent"]
        > test1_same_lang["ctrl_language_centroid"]["per_branch_acc"]["continent"] + 0.25
        and test1_same_lang["zero_nn_physics"]["per_branch_acc"]["currency"] >= 0.70
        and test1_same_lang["zero_nn_physics"]["per_branch_acc"]["capital"] >= 0.25
        and test1_same_lang["zero_nn_physics"]["simultaneous_all4_acc"] >= 0.25
        and test1_same_lang["ctrl_language_centroid"]["simultaneous_differing_branches_acc"] <= 0.05
        and test1_same_lang["ctrl_haar_random"]["simultaneous_all4_acc"] <= 0.05
        and cf_summary["max_anchor_drift"] == 0.0
        and cf_summary["clr_target_flip_acc"] >= 0.70
        and cf_summary["frozen_target_flip_acc"] == 0.0
        and cf_summary["haar_target_flip_acc"] <= 0.20
        and cf_summary["mean_clr_margin_lift_vs_frozen"] >= 4.0
        and cf_summary["mean_clr_collateral_retention"] > cf_summary["mean_full_swap_collateral_retention"] + 0.20
    )

    return {
        "passed": bool(passed),
        "mode": "dry_run_synthetic_donor_decoding_verification",
        "donor_core": {
            "n_train_entities": len(core.train_idx),
            "n_test_entities": len(core.test_idx),
            "n_branch_features": n_donor,
            "donor_continent_excluded": bool(core.donor_continent_excluded),
            "dim_eff": int(core.dim_eff),
            "entanglement_s2": float(core.entanglement_s2),
            "entanglement_pr": float(core.entanglement_pr),
            "entanglement_identity_residual": float(core.entanglement_residual),
            "procrustes_orth_err": float(mp.orth_err),
        },
        "recipient_baseline_recall": float(base_recall_rate),
        "test1_single_injection_same_language": test1_same_lang,
        "test1_single_injection_cross_language": test1_cross_lang,
        "test2_counterfactual_external_living_swap": {
            "summary": cf_summary,
            "per_swap": cf_rows,
        },
    }


# --------------------------------------------------------------------------- #
# Mode 2: Real Live Open-LLM Pilot / 5-LLM Colab GPU Execution (`--mode live-llm`)
# --------------------------------------------------------------------------- #


def _match_aliases(generated_text: str, aliases: Sequence[str]) -> bool:
    """Bounded word-boundary regex alias match (prevents e.g. 'European Union' matching 'euro')."""
    txt = generated_text.strip().lower()
    first_clause = txt.split("\n")[0].split(".")[0].split(";")[0].strip()
    for a in aliases:
        al = a.strip().lower()
        if not al:
            continue
        if re.search(rf"(?<!\w){re.escape(al)}(?!\w)", first_clause) is not None:
            return True
    return False


def _locate_subject_last_token_idx(tokenizer: Any, prompt: str, subject: str) -> Tuple[List[int], int]:
    """Locate the exact final token index of `subject` in a shared-prefix subject-first prompt."""
    pos = prompt.rfind(subject)
    _require(pos >= 0, f"Subject {subject!r} not found in prompt")
    prefix_incl = prompt[: pos + len(subject)]
    ids_prefix = tokenizer(prefix_incl, add_special_tokens=True)["input_ids"]
    ids_full = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    _require(len(ids_prefix) >= 1 and len(ids_full) >= len(ids_prefix), "Invalid tokenization length")
    idx = len(ids_prefix) - 1
    if ids_full[: len(ids_prefix)] != ids_prefix:
        idx = max(0, min(len(ids_prefix) - 1, len(ids_full) - 2))
    return list(ids_full), int(idx)


def _select_device(requested: str) -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _extract_hidden(output: Any) -> Any:
    return output[0] if isinstance(output, tuple) else output


def _replace_hidden(output: Any, new_h: Any) -> Any:
    if isinstance(output, tuple):
        return (new_h,) + output[1:]
    return new_h


def run_live_llm_model(
    model_key: str,
    model_path_or_repo: str,
    layer_idx: int,
    device_str: str,
    local_files_only: bool,
    seed: int = 20261221,
) -> Dict[str, Any]:
    """
    Execute the exact preregistered ZN-H2 Single-Injection Multi-Branch +
    Counterfactual External Swap benchmark on a real open LLM (MPS/CUDA/CPU).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    core = LivingEntityAttributeHankelCore.build(COUNTRY_COHORT, dim_max=25)
    rng = np.random.default_rng(seed)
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

    # Verify exact token-ID prefix equality up through `{subject}` across ALL 4 branches!
    for e in core.entities:
        nm = e["name"]
        prefixes = []
        for rel in ALL_RELATIONS:
            ids_r, si_r = _locate_subject_last_token_idx(tokenizer, PROMPT_TEMPLATES[rel].format(subject=nm), nm)
            prefixes.append((ids_r[: si_r + 1], si_r))
        for k in range(1, len(prefixes)):
            _require(
                prefixes[k] == prefixes[0],
                f"Subject token prefix mismatch for {nm!r} between branches ({prefixes[0][1]} vs {prefixes[k][1]})",
            )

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
        inject_vec_t: Optional[Any],
        candidate_str: str,
    ) -> float:
        """Exact full multi-token conditional log-probability sum log P(cand_tokens | prompt, h_inj)."""
        c_ids = tokenizer(" " + candidate_str.strip(), add_special_tokens=False)["input_ids"]
        if not c_ids:
            return -100.0
        full_ids = prompt_ids + list(c_ids)
        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        plen = len(prompt_ids)
        fired = [False]

        def _hook(_mod: Any, _in: Any, out: Any) -> Any:
            if inject_vec_t is None:
                return out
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
        if inject_vec_t is not None:
            _require(fired[0], "Continuation scoring injection hook did not fire")
        return float(total_lp)

    def _run_injected_branch(
        prompt: str,
        subject: str,
        inject_vec: Optional[np.ndarray],
        score_candidates: Optional[Sequence[str]] = None,
    ) -> Tuple[str, Dict[str, float]]:
        ids, si = _locate_subject_last_token_idx(tokenizer, prompt, subject)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        plen = len(ids)
        cand_logp: Dict[str, float] = {}

        vec_t = None
        if inject_vec is not None:
            vec_t = torch.tensor(inject_vec, dtype=dtype, device=device)

        fired_gen = [False]

        def _hook_gen(_mod: Any, _in: Any, out: Any) -> Any:
            if vec_t is None:
                return out
            h = _extract_hidden(out)
            if (not fired_gen[0]) and h.shape[1] == plen:
                fired_gen[0] = True
                h2 = h.clone()
                h2[0, si, :] = vec_t
                return _replace_hidden(out, h2)
            return out

        h_gen = layers[layer_idx].register_forward_hook(_hook_gen)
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
            h_gen.remove()
        if vec_t is not None:
            _require(fired_gen[0], "Generation injection hook did not fire")
        gen_txt = tokenizer.decode(gen_out.sequences[0, plen:], skip_special_tokens=True)

        if score_candidates:
            first_step_lp = torch.log_softmax(gen_out.scores[0][0].float(), dim=-1)
            seen_cands: set[str] = set()
            for cand in score_candidates:
                key = cand.strip().lower()
                if key in seen_cands:
                    continue
                seen_cands.add(key)
                c_ids = tokenizer(" " + cand.strip(), add_special_tokens=False)["input_ids"]
                if not c_ids:
                    cand_logp[key] = -100.0
                elif len(c_ids) == 1:
                    cand_logp[key] = float(first_step_lp[c_ids[0]].item())
                else:
                    cand_logp[key] = _score_continuation_logprob(ids, si, vec_t, cand)
        return gen_txt, cand_logp

    # Stage 1: Extract subject hidden states strictly from the shared prefix (capital prompt)
    # and verify exact causal invariance across ALL FOUR branches on the 12 test countries!
    d_model = int(model.config.hidden_size)
    H_subj = np.zeros((len(core.entities), d_model), dtype=np.float64)
    base_recall: Dict[str, Dict[str, bool]] = {}
    max_subject_prefix_diff = 0.0

    for i, e in enumerate(core.entities):
        name = e["name"]
        h_cap, txt_cap = _capture_subject_state(PROMPT_TEMPLATES["capital"].format(subject=name), name)
        H_subj[i] = h_cap
        if e["split"] == "test":
            h_lang, txt_lang = _capture_subject_state(PROMPT_TEMPLATES["language"].format(subject=name), name)
            h_curr, txt_curr = _capture_subject_state(PROMPT_TEMPLATES["currency"].format(subject=name), name)
            h_cont, txt_cont = _capture_subject_state(PROMPT_TEMPLATES["continent"].format(subject=name), name)
            for h_other in (h_lang, h_curr, h_cont):
                max_subject_prefix_diff = max(max_subject_prefix_diff, float(np.linalg.norm(h_cap - h_other)))
            base_recall[name] = {
                "capital": _match_aliases(txt_cap, e["aliases"]["capital"]),
                "language": _match_aliases(txt_lang, e["aliases"]["language"]),
                "currency": _match_aliases(txt_curr, e["aliases"]["currency"]),
                "continent": _match_aliases(txt_cont, e["aliases"]["continent"]),
            }

    # Fit ONE rigid orthogonal Procrustes rotation strictly on the 26 TRAIN countries!
    mp = RigidCenteredShellMap.fit(core.Z_all[core.train_idx], H_subj[core.train_idx], d_proj=core.dim_eff)
    R_haar = sample_haar_orthogonal(mp.d_eff, rng, det=+1)
    Z_lang_ctrl = _build_language_class_centroid_Z(core)

    # Stage 2: Single-Injection Multi-Branch Steering (Same-Language & Cross-Language!)
    def _run_live_swap_suite(pairs: Sequence[Tuple[str, str]], arm_mode: str) -> Dict[str, Any]:
        directed = [(a, b) for a, b in pairs] + [(b, a) for a, b in pairs]
        branch_hits = {r: 0 for r in ALL_RELATIONS}
        sim_all4 = 0
        sim_diff = 0
        rows: List[Dict[str, Any]] = []

        for base_name, donor_name in directed:
            bi = core.name_to_idx[base_name]
            di = core.name_to_idx[donor_name]
            base_e = core.entities[bi]
            donor_e = core.entities[di]

            if arm_mode == "zero_nn_physics":
                h_inj = mp.transform_centered_shell(core.Z_all[di])[0]
            elif arm_mode == "oracle_donor_hidden":
                h_inj = H_subj[di]
            elif arm_mode == "ctrl_language_centroid":
                h_inj = mp.transform_centered_shell(Z_lang_ctrl[di])[0]
            elif arm_mode == "ctrl_haar_random":
                h_inj = mp.transform_centered_shell(core.Z_all[di], R_override=R_haar)[0]
            else:
                raise ValueError(f"Unknown arm_mode: {arm_mode}")

            ok_all4 = True
            ok_diff = True
            b_rec: Dict[str, Any] = {}
            for rel in ALL_RELATIONS:
                prompt = PROMPT_TEMPLATES[rel].format(subject=base_name)
                want_str = str(donor_e[rel])
                orig_str = str(base_e[rel])
                txt, lps = _run_injected_branch(prompt, base_name, h_inj, score_candidates=[want_str, orig_str])
                ok_new = _match_aliases(txt, donor_e["aliases"][rel])
                same_ans = want_str.strip().lower() == orig_str.strip().lower()
                ok_no = True if same_ans else (not _match_aliases(txt, base_e["aliases"][rel]))
                hit = bool(ok_new and ok_no)
                branch_hits[rel] += int(hit)
                if not hit:
                    ok_all4 = False
                    if not same_ans:
                        ok_diff = False
                b_rec[rel] = {
                    "orig": orig_str,
                    "want": want_str,
                    "gen": txt.strip()[:40],
                    "hit": hit,
                    "lp_want": lps.get(want_str.strip().lower()),
                    "lp_orig": lps.get(orig_str.strip().lower()),
                }
            sim_all4 += int(ok_all4)
            sim_diff += int(ok_diff)
            rows.append({"base": base_name, "donor": donor_name, "all4_hit": ok_all4, "diff_branches_hit": ok_diff, "branches": b_rec})

        n = max(len(directed), 1)
        return {
            "n_swaps": len(directed),
            "per_branch_acc": {r: float(branch_hits[r] / n) for r in ALL_RELATIONS},
            "simultaneous_all4_acc": float(sim_all4 / n),
            "simultaneous_differing_branches_acc": float(sim_diff / n),
            "samples": rows[:4],
        }

    live_same = {
        arm: _run_live_swap_suite(SAME_LANG_PAIRS, arm)
        for arm in ("zero_nn_physics", "oracle_donor_hidden", "ctrl_language_centroid", "ctrl_haar_random")
    }
    live_cross = {
        arm: _run_live_swap_suite(CROSS_LANG_PAIRS, arm)
        for arm in ("zero_nn_physics", "oracle_donor_hidden", "ctrl_language_centroid", "ctrl_haar_random")
    }

    # Stage 3: Counterfactual Known-Attribute External Physics Swap + Controls Behind Frozen R
    cf_rows: List[Dict[str, Any]] = []
    for spec in COUNTERFACTUAL_SWAPS:
        ent = spec["entity"]
        t_rel = spec["target_rel"]
        orig_val = spec["orig_val"]
        cf_val = spec["cf_val"]
        peer_idx = core.name_to_idx[spec["full_swap_peer"]]
        upd = core.counterfactual_external_edits(ent, t_rel, cf_val)

        h_frz = mp.transform_centered_shell(upd["z_orig"])[0]
        h_clr = mp.transform_centered_shell(upd["z_cf_clr"])[0]
        h_dir = mp.transform_centered_shell(upd["z_cf_direct"])[0]
        h_full = mp.transform_centered_shell(core.Z_all[peer_idx])[0]
        h_hr = mp.transform_centered_shell(upd["z_cf_clr"], R_override=R_haar)[0]

        prompt_t = PROMPT_TEMPLATES[t_rel].format(subject=ent)
        txt_frz, lp_frz = _run_injected_branch(prompt_t, ent, h_frz, score_candidates=[cf_val, orig_val])
        txt_clr, lp_clr = _run_injected_branch(prompt_t, ent, h_clr, score_candidates=[cf_val, orig_val])
        txt_dir, lp_dir = _run_injected_branch(prompt_t, ent, h_dir, score_candidates=[cf_val, orig_val])
        txt_full, lp_full = _run_injected_branch(prompt_t, ent, h_full, score_candidates=[cf_val, orig_val])
        txt_hr, lp_hr = _run_injected_branch(prompt_t, ent, h_hr, score_candidates=[cf_val, orig_val])

        def _margin(lpm: Dict[str, float]) -> float:
            return float(lpm.get(cf_val.strip().lower(), 0.0) - lpm.get(orig_val.strip().lower(), 0.0))

        e_rec = core.entities[core.name_to_idx[ent]]
        collat_rels = [r for r in ALL_RELATIONS if r != t_rel]
        collat_clr = 0
        collat_dir = 0
        collat_full = 0
        collat_frz = 0
        for r in collat_rels:
            pr = PROMPT_TEMPLATES[r].format(subject=ent)
            t_c, _ = _run_injected_branch(pr, ent, h_clr)
            t_d, _ = _run_injected_branch(pr, ent, h_dir)
            t_u, _ = _run_injected_branch(pr, ent, h_full)
            t_f, _ = _run_injected_branch(pr, ent, h_frz)
            collat_clr += int(_match_aliases(t_c, e_rec["aliases"][r]))
            collat_dir += int(_match_aliases(t_d, e_rec["aliases"][r]))
            collat_full += int(_match_aliases(t_u, e_rec["aliases"][r]))
            collat_frz += int(_match_aliases(t_f, e_rec["aliases"][r]))

        cf_alias_set = {cf_val.strip().lower()}
        for ce in core.entities:
            if str(ce[t_rel]).strip().lower() == cf_val.strip().lower():
                for al in ce["aliases"][t_rel]:
                    cf_alias_set.add(al.strip().lower())
        cf_aliases = sorted(cf_alias_set)
        orig_ok_frz = _match_aliases(txt_frz, e_rec["aliases"][t_rel])
        clr_hit = _match_aliases(txt_clr, cf_aliases)
        dir_hit = _match_aliases(txt_dir, cf_aliases)
        full_hit = _match_aliases(txt_full, cf_aliases)
        hr_hit = _match_aliases(txt_hr, cf_aliases)
        cf_rows.append(
            {
                "entity": ent,
                "target_rel": t_rel,
                "orig_val": orig_val,
                "cf_val": cf_val,
                "full_swap_peer": spec["full_swap_peer"],
                "dk_bond_norm": float(upd["dk_bond_norm"]),
                "anchor_drift": float(upd["anchor_drift"]),
                "frozen_gen": txt_frz.strip()[:30],
                "clr_gen": txt_clr.strip()[:30],
                "direct_gen": txt_dir.strip()[:30],
                "full_swap_gen": txt_full.strip()[:30],
                "haar_gen": txt_hr.strip()[:30],
                "frozen_orig_correct": bool(orig_ok_frz),
                "frozen_target_hit": _match_aliases(txt_frz, cf_aliases),
                "clr_target_hit": bool(clr_hit),
                "clr_paired_orig_to_cf_flip": bool(orig_ok_frz and clr_hit),
                "direct_static_target_hit": bool(dir_hit),
                "full_swap_target_hit": bool(full_hit),
                "haar_target_hit": bool(hr_hit),
                "clr_margin_lift_vs_frozen": float(_margin(lp_clr) - _margin(lp_frz)),
                "direct_margin_lift_vs_frozen": float(_margin(lp_dir) - _margin(lp_frz)),
                "full_swap_margin_lift_vs_frozen": float(_margin(lp_full) - _margin(lp_frz)),
                "clr_collateral_retention": float(collat_clr / float(len(collat_rels))),
                "direct_collateral_retention": float(collat_dir / float(len(collat_rels))),
                "full_swap_collateral_retention": float(collat_full / float(len(collat_rels))),
                "frozen_collateral_retention": float(collat_frz / float(len(collat_rels))),
            }
        )

    del model, tokenizer
    if device == "cuda":
        torch.cuda.empty_cache()

    base_rec_vals = [float(ok) for d in base_recall.values() for ok in d.values()]
    cf_summary = {
        "n_counterfactuals": len(cf_rows),
        "max_anchor_drift": float(max(r["anchor_drift"] for r in cf_rows)),
        "mean_dk_bond_norm": float(np.mean([r["dk_bond_norm"] for r in cf_rows])),
        "frozen_orig_correct_rate": float(np.mean([r["frozen_orig_correct"] for r in cf_rows])),
        "frozen_target_flip_acc": float(np.mean([r["frozen_target_hit"] for r in cf_rows])),
        "clr_target_flip_acc": float(np.mean([r["clr_target_hit"] for r in cf_rows])),
        "clr_paired_orig_to_cf_rate": float(np.mean([r["clr_paired_orig_to_cf_flip"] for r in cf_rows])),
        "direct_static_target_flip_acc": float(np.mean([r["direct_static_target_hit"] for r in cf_rows])),
        "full_swap_target_flip_acc": float(np.mean([r["full_swap_target_hit"] for r in cf_rows])),
        "haar_target_flip_acc": float(np.mean([r["haar_target_hit"] for r in cf_rows])),
        "mean_clr_margin_lift_vs_frozen": float(np.mean([r["clr_margin_lift_vs_frozen"] for r in cf_rows])),
        "mean_direct_margin_lift_vs_frozen": float(np.mean([r["direct_margin_lift_vs_frozen"] for r in cf_rows])),
        "mean_clr_collateral_retention": float(np.mean([r["clr_collateral_retention"] for r in cf_rows])),
        "mean_direct_collateral_retention": float(np.mean([r["direct_collateral_retention"] for r in cf_rows])),
        "mean_full_swap_collateral_retention": float(np.mean([r["full_swap_collateral_retention"] for r in cf_rows])),
        "mean_frozen_collateral_retention": float(np.mean([r["frozen_collateral_retention"] for r in cf_rows])),
    }

    return {
        "model_key": model_key,
        "layer_idx": int(layer_idx),
        "device": device,
        "d_model": d_model,
        "donor_continent_excluded": bool(core.donor_continent_excluded),
        "procrustes_dim_eff": int(mp.d_eff),
        "procrustes_orth_err": float(mp.orth_err),
        "max_subject_prefix_causal_invariance_diff": float(max_subject_prefix_diff),
        "baseline_recall_mean": float(np.mean(base_rec_vals)),
        "baseline_recall_per_test_country": base_recall,
        "test1_single_injection_same_language": live_same,
        "test1_single_injection_cross_language": live_cross,
        "test2_counterfactual_external_living_swap": {
            "summary": cf_summary,
            "per_swap": cf_rows,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="ZN-H2: Single-Injection Multi-Branch & Counterfactual External Swap Harness")
    ap.add_argument("--mode", choices=("dry-run", "live-llm"), default="dry-run")
    ap.add_argument("--models", nargs="+", default=["qwen25_7b"], help="Model keys for --mode live-llm")
    ap.add_argument("--model-path", type=str, default=None, help="Optional explicit local snapshot dir for single live model")
    ap.add_argument("--device", type=str, default="auto", help="auto|cuda|mps|cpu")
    ap.add_argument("--local-files-only", action="store_true", help="Require strictly offline cached HF snapshots")
    ap.add_argument("--out", type=str, default=None, help="Output JSON receipt path")
    ap.add_argument("--confirmatory", action="store_true", help="Fail closed if Git HEAD is dirty")
    args = ap.parse_args()

    git_info = get_git_info()
    if args.confirmatory and git_info["dirty"]:
        raise RuntimeError("Confirmatory run refused on dirty Git working tree.")

    bundle_manifest, bundle_sha = compute_bundle_manifest()

    if args.mode == "dry-run":
        result = run_dryrun_verification(seed=20261221)
        out_path = Path(args.out) if args.out else DEFAULT_DRYRUN_RECEIPT
        all_passed = bool(result["passed"])
        receipt: Dict[str, Any] = {
            "schema_version": "zn_h2_multibranch_steering/v1.1.0",
            "experiment": "ZN-H2",
            "mode": "dry-run",
            "epistemic_tier": "PRELIMINARY / EXPLORATORY",
            "all_passed": all_passed,
            "confirmatory": bool(args.confirmatory),
            "git": git_info,
            "pre_run_bundle_sha256": bundle_sha,
            "bundle_manifest": bundle_manifest,
            "dryrun_verification": result,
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
                seed=20261221,
            )
        out_path = Path(args.out) if args.out else DEFAULT_LIVE_RECEIPT
        all_passed = all(
            m["procrustes_orth_err"] <= 1e-11
            and m["max_subject_prefix_causal_invariance_diff"] <= 1e-3
            and m["donor_continent_excluded"]
            and m["test2_counterfactual_external_living_swap"]["summary"]["max_anchor_drift"] == 0.0
            for m in per_model.values()
        )
        receipt = {
            "schema_version": "zn_h2_multibranch_steering/v1.1.0",
            "experiment": "ZN-H2",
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

    print(f"[ZN-H2 | {args.mode}] ALL_PASSED={all_passed} | sha256={digest}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
