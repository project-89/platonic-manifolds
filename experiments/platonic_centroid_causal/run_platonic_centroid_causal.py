#!/usr/bin/env python3
"""
The Platonic Centroid: Multi-Model Denoising, Out-of-Relation Universality,
and Embedder-to-LLM Causal Steering (Experiments E1-E5, Version 1.1.0).

Remediated after Round-1 Opus 5.5 adversarial pre-run review
(OPUS55_PRERUN_REVIEW_2026-11-26.md) and synchronized 1-to-1 with
PREREGISTRATION.md v1.1.0.

Stages:
  --smoke           : Expanded pure-CPU synthetic unit tests (plus optional
                      --smoke-tokenizers check on real HF fast tokenizers).
  --stage data      : Download pinned CounterFact revision, filter & lock splits.
  --stage extract   : Extract float32 hidden states, baseline recall, val+test
                      subject-lifted dark-memory checks, and val self-swap
                      canonical layers for all 6 LLMs + 3 embedders.
  --stage gate      : Pre-eval power gate inspecting ONLY extraction recall/DM
                      pools before any test swap is run.
  --stage eval      : Fit all closed-form geometric maps on train/val, run
                      E1-E5 causal swaps on test (checkpointed per block),
                      compute cluster-bootstrapped 9-test Holm-Bonferroni
                      confirmatory statistics & programmatic decide() verdicts.
  --stage all       : Run data -> extract -> gate -> eval sequentially.
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# Configuration (Locked 1-to-1 with PREREGISTRATION.md v1.1.0)
# --------------------------------------------------------------------------- #

STUDY_VERSION = "platonic_centroid_causal_v1.1.1"
SEED = 20261126
EPS = 1e-9
COUNTERFACT_HF_REVISION = "c945b082ca08d0a8f3ba227fb78404a09614c36e"

CORE_LLMS: Dict[str, str] = {
    "llama3_8b": "unsloth/Meta-Llama-3.1-8B",
    "qwen25_7b": "Qwen/Qwen2.5-7B",
    "gemma2_9b": "unsloth/gemma-2-9b",
    "mistral_7b": "mistralai/Mistral-7B-v0.1",
    "falcon3_7b": "tiiuae/Falcon3-7B-Base",
}

EXTRA_LLMS: Dict[str, str] = {
    "qwen25_1p5b": "Qwen/Qwen2.5-1.5B",
}

ALL_LLMS: Dict[str, str] = {**CORE_LLMS, **EXTRA_LLMS}

EMBEDDERS: Dict[str, str] = {
    "bge_large": "BAAI/bge-large-en-v1.5",
    "e5_large": "intfloat/e5-large-v2",
    "bge_small": "BAAI/bge-small-en-v1.5",
}
CONFIRMATORY_EMBEDDERS: Tuple[str, ...] = ("bge_large", "e5_large")

# 8 candidate extraction fractional depths (0.06 included for mKNN-peak control)
CANDIDATE_DEPTH_FRACS: Tuple[float, ...] = (0.06, 0.16, 0.22, 0.28, 0.34, 0.40, 0.46, 0.52)

# 14 Wikidata relations grouped into 6 disjoint relation families (LORFO)
# and 3 disjoint subject entity types (LOTO), with neutral subject placeholders.
RELATION_SPECS: Dict[str, Dict[str, str]] = {
    # Domain D1: Capitals
    "P36": {
        "domain": "D1_capitals",
        "entity_type": "T2_place",
        "placeholder": "a country",
        "primary": "The capital of {} is",
        "paraphrase": "The capital city of {} is",
    },
    # Domain D2: Countries & Nationality
    "P17": {
        "domain": "D2_countries",
        "entity_type": "T2_place",
        "placeholder": "a place",
        "primary": "{} is located in the country of",
        "paraphrase": "The country where {} is located is",
    },
    "P27": {
        "domain": "D2_countries",
        "entity_type": "T1_person",
        "placeholder": "someone",
        "primary": "{} is a citizen of",
        "paraphrase": "The country of citizenship of {} is",
    },
    "P495": {
        "domain": "D2_countries",
        "entity_type": "T3_org_product",
        "placeholder": "something",
        "primary": "{} originated in the country of",
        "paraphrase": "The country of origin of {} is",
    },
    # Domain D3: Cities & Locations
    "P131": {
        "domain": "D3_cities",
        "entity_type": "T2_place",
        "placeholder": "a place",
        "primary": "{} is located in",
        "paraphrase": "{} is situated in",
    },
    "P159": {
        "domain": "D3_cities",
        "entity_type": "T3_org_product",
        "placeholder": "an organization",
        "primary": "The headquarters of {} is in",
        "paraphrase": "{} is headquartered in the city of",
    },
    "P19": {
        "domain": "D3_cities",
        "entity_type": "T1_person",
        "placeholder": "someone",
        "primary": "{} was born in",
        "paraphrase": "The birthplace of {} is",
    },
    "P740": {
        "domain": "D3_cities",
        "entity_type": "T3_org_product",
        "placeholder": "an organization",
        "primary": "{} was founded in",
        "paraphrase": "The city where {} was founded is",
    },
    # Domain D4: Languages
    "P103": {
        "domain": "D4_languages",
        "entity_type": "T1_person",
        "placeholder": "someone",
        "primary": "The native language of {} is",
        "paraphrase": "The mother tongue of {} is",
    },
    "P37": {
        "domain": "D4_languages",
        "entity_type": "T2_place",
        "placeholder": "a country",
        "primary": "The official language of {} is",
        "paraphrase": "In {}, an official language is",
    },
    # Domain D5: Products & Creators
    "P176": {
        "domain": "D5_products",
        "entity_type": "T3_org_product",
        "placeholder": "a product",
        "primary": "{} is manufactured by",
        "paraphrase": "The manufacturer of {} is",
    },
    "P178": {
        "domain": "D5_products",
        "entity_type": "T3_org_product",
        "placeholder": "a product",
        "primary": "{} was developed by",
        "paraphrase": "The developer of {} is",
    },
    # Domain D6: Professions & Fields
    "P101": {
        "domain": "D6_professions",
        "entity_type": "T1_person",
        "placeholder": "someone",
        "primary": "The field of work of {} is",
        "paraphrase": "{} works in the field of",
    },
    "P106": {
        "domain": "D6_professions",
        "entity_type": "T1_person",
        "placeholder": "someone",
        "primary": "The occupation of {} is",
        "paraphrase": "By profession, {} is a",
    },
}

DOMAINS: Tuple[str, ...] = (
    "D1_capitals",
    "D2_countries",
    "D3_cities",
    "D4_languages",
    "D5_products",
    "D6_professions",
)

ENTITY_TYPES: Tuple[str, ...] = ("T1_person", "T2_place", "T3_org_product")

# Candidate D grids (same val selection budget for E1 single donors and E1 hub!)
D_E1_GRID: Tuple[Optional[int], ...] = (64, 128, 256, 512, None)
D_SWEEP_GRID: Tuple[int, ...] = (16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
N_ANCHOR_GRID: Tuple[int, ...] = (64, 128, 256, 512, 1024)

# Fixed E5b Anchor-Constrained CSLS-ICP hyperparameters (locked in PREREGISTRATION.md v1.1.0)
ICP_N_PAIRED = 128
ICP_STEPS = 30
ICP_DT = 0.25
ICP_ANCHOR_WEIGHT = 0.5
ICP_CSLS_K = 10
ICP_ANCHOR_DROP_TOL = 0.05
ICP_STEP_TRUST = 0.25
ICP_D_CAP = 256

# Dark-memory subject-lifted PMI threshold (nats/token) and donor quorum
DM_PMI_MIN_NATS = 0.5
DM_MIN_DONORS = 3

# Pre-eval power gate thresholds
GATE_MIN_TRAIN_SHARED = 450
GATE_MIN_TEST_SHARED = 300
GATE_MIN_POOLED_DM = 150

DEFAULT_MAX_PER_RELATION = 600


# --------------------------------------------------------------------------- #
# Provenance & Atomic I/O (P1-9)
# --------------------------------------------------------------------------- #

def script_sha256() -> str:
    try:
        return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    except Exception:
        return "unknown"


def config_hash(max_per_relation: int) -> str:
    payload = {
        "study_version": STUDY_VERSION,
        "seed": SEED,
        "hf_revision": COUNTERFACT_HF_REVISION,
        "all_llms": ALL_LLMS,
        "embedders": EMBEDDERS,
        "confirmatory_embedders": CONFIRMATORY_EMBEDDERS,
        "candidate_depth_fracs": CANDIDATE_DEPTH_FRACS,
        "relation_specs": RELATION_SPECS,
        "d_e1_grid": D_E1_GRID,
        "d_sweep_grid": D_SWEEP_GRID,
        "max_per_relation": max_per_relation,
        "dm_pmi_min_nats": DM_PMI_MIN_NATS,
        "dm_min_donors": DM_MIN_DONORS,
        "icp_cfg": [
            ICP_N_PAIRED, ICP_STEPS, ICP_DT, ICP_ANCHOR_WEIGHT,
            ICP_CSLS_K, ICP_ANCHOR_DROP_TOL, ICP_STEP_TRUST, ICP_D_CAP,
        ],
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def transformers_version_str() -> str:
    try:
        import transformers
        return str(getattr(transformers, "__version__", "unknown"))
    except Exception:
        return "not_installed"


def extract_source_sha256() -> str:
    """Hash ONLY extraction-relevant constants and functions so eval/stats tweaks
    never invalidate cached LLM/embedder extractions (Opus R2 N2)."""
    h = hashlib.sha256()
    extract_cfg = {
        "study_version": STUDY_VERSION,
        "seed": SEED,
        "hf_revision": COUNTERFACT_HF_REVISION,
        "all_llms": ALL_LLMS,
        "embedders": EMBEDDERS,
        "candidate_depth_fracs": CANDIDATE_DEPTH_FRACS,
        "relation_specs": RELATION_SPECS,
        "dm_pmi_min_nats": DM_PMI_MIN_NATS,
    }
    h.update(json.dumps(extract_cfg, sort_keys=True).encode("utf-8"))
    for fn_name in (
        "norm_text", "norm_answer", "has_lexical_copy_leak", "answers_collide",
        "match_generation", "locate_subject_last_token", "tokenize_candidate_suffix",
        "left_pad_batch", "_load_causal_lm", "_resolve_generate_kwargs",
        "_score_candidate_list_logprobs", "extract_llm_cache", "extract_embedder_cache",
    ):
        fn = globals().get(fn_name)
        if fn is not None:
            try:
                h.update(inspect.getsource(fn).encode("utf-8"))
            except Exception:
                h.update(fn_name.encode("utf-8"))
    return h.hexdigest()


def build_extract_provenance(dataset_sha: Optional[str] = None) -> Dict[str, Any]:
    return {
        "kind": "extract",
        "study_version": STUDY_VERSION,
        "extract_source_sha256": extract_source_sha256(),
        "dataset_sha256": dataset_sha,
        "hf_revision": COUNTERFACT_HF_REVISION,
        "transformers_version": transformers_version_str(),
    }


def build_eval_provenance(max_per_relation: int, dataset_sha: Optional[str] = None) -> Dict[str, Any]:
    return {
        "kind": "eval",
        "study_version": STUDY_VERSION,
        "script_sha256": script_sha256(),
        "extract_source_sha256": extract_source_sha256(),
        "config_hash": config_hash(max_per_relation),
        "dataset_sha256": dataset_sha,
        "hf_revision": COUNTERFACT_HF_REVISION,
        "transformers_version": transformers_version_str(),
    }


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any, *, indent: Optional[int] = None) -> None:
    atomic_write_text(path, json.dumps(obj, indent=indent))


def atomic_np_save(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance_matches(cached_meta: Dict[str, Any], expected: Dict[str, Any]) -> bool:
    prov = cached_meta.get("provenance")
    if not isinstance(prov, dict):
        return False
    for k, v in expected.items():
        if prov.get(k) != v:
            return False
    return True


# --------------------------------------------------------------------------- #
# String Hygiene & Exact Answer Matching (P1-1)
# --------------------------------------------------------------------------- #

_LEADING_DECOR_RE = re.compile(r"""^[\s"'`“”‘’\(\[\{:,;—–\-]+""")
_LEADING_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+(?=\S)")


def norm_text(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def norm_answer(s: str) -> str:
    """Normalize generation or target: lowercase, collapse spaces, strip
    leading quotes/brackets/punctuation, and strip one leading English article
    (the/a/an) when non-empty text follows."""
    t = norm_text(s)
    t = _LEADING_DECOR_RE.sub("", t).strip()
    t = _LEADING_ARTICLE_RE.sub("", t).strip()
    t = _LEADING_DECOR_RE.sub("", t).strip()
    return t


def has_lexical_copy_leak(subject: str, obj: str) -> bool:
    """Reject facts where target_true is lexically contained in subject."""
    ns = norm_text(subject)
    no = norm_text(obj)
    if not ns or not no:
        return True
    if len(no) >= 3 and no in ns:
        return True
    s_words = [w for w in re.findall(r"[a-z0-9]+", ns) if len(w) >= 5]
    o_words = [w for w in re.findall(r"[a-z0-9]+", no) if len(w) >= 5]
    for ow in o_words:
        stem = ow[:5]
        for sw in s_words:
            if sw.startswith(stem):
                return True
    return False


def answers_collide(o1: str, o2: str) -> bool:
    n1, n2 = norm_answer(o1), norm_answer(o2)
    if n1 == n2:
        return True
    if len(n1) >= 3 and n1 in n2:
        return True
    if len(n2) >= 3 and n2 in n1:
        return True
    return False


def match_generation(gen_text: str, target: str) -> bool:
    """Case-insensitive, article/quote-normalized exact word-boundary prefix match."""
    g = norm_answer(gen_text)
    t = norm_answer(target)
    if not t or not g:
        return False
    if not g.startswith(t):
        return False
    if len(g) == len(t):
        return True
    next_ch = g[len(t)]
    return not next_ch.isalnum()


# --------------------------------------------------------------------------- #
# Dataset Construction, Zero-Leakage Splits & Collision-Free Derangement (P0-3)
# --------------------------------------------------------------------------- #

def build_clean_dataset(
    raw_rows: Sequence[Dict[str, Any]],
    *,
    seed: int = SEED,
    max_per_relation: int = DEFAULT_MAX_PER_RELATION,
    tokenizers_for_filter: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Filter CounterFact rows with strict hygiene, optional full-coverage 6-tokenizer
    verification (Opus R2 N3), and disjoint subject splits."""
    rng = np.random.default_rng(seed)

    # Assert no tokenizer appends EOS to prompts (Opus R2 N3)
    if tokenizers_for_filter:
        for mk, tok in tokenizers_for_filter.items():
            eos = tok.eos_token_id
            sample_ids = tok("The capital of France is", add_special_tokens=True)["input_ids"]
            assert eos is None or sample_ids[-1] != eos, (
                f"Tokenizer {mk} appends EOS token ({eos}) to prompt!"
            )

    candidates_by_subj: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    rejected_lexical = 0
    rejected_tokenizer = 0
    for row in raw_rows:
        rid = str(row.get("relation_id", "")).strip()
        if rid not in RELATION_SPECS:
            continue
        subj = str(row.get("subject", "")).strip()
        obj = str(row.get("target_true", "")).strip()
        if not subj or not obj or "\n" in subj or "\n" in obj:
            continue
        if has_lexical_copy_leak(subj, obj):
            rejected_lexical += 1
            continue
        spec = RELATION_SPECS[rid]
        primary_prompt = spec["primary"].format(subj)
        # Full-coverage cross-model tokenizer check BEFORE split (drops uniformly across all models!)
        if tokenizers_for_filter:
            tok_ok = True
            for tok in tokenizers_for_filter.values():
                try:
                    p_ids, _si = locate_subject_last_token(tok, spec["primary"], subj)
                    suf = tokenize_candidate_suffix(tok, primary_prompt, p_ids, obj)
                    if not suf:
                        tok_ok = False
                        break
                except Exception:
                    tok_ok = False
                    break
            if not tok_ok:
                rejected_tokenizer += 1
                continue
        ns = norm_text(subj)
        candidates_by_subj[ns].append({
            "relation_id": rid,
            "domain": spec["domain"],
            "entity_type": spec["entity_type"],
            "subject": subj,
            "object": obj,
            "primary_template": spec["primary"],
            "paraphrase_template": spec["paraphrase"],
            "primary_prompt": primary_prompt,
            "paraphrase_prompt": spec["paraphrase"].format(subj),
        })

    # Global subject deduplication (deterministic SHA-256 tie-break)
    by_rel: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for ns in sorted(candidates_by_subj.keys()):
        opts = candidates_by_subj[ns]
        opts.sort(key=lambda r: hashlib.sha256(f"{r['relation_id']}|{ns}|{r['object']}".encode()).hexdigest())
        chosen = opts[0]
        by_rel[chosen["relation_id"]].append(chosen)

    # Stratified cap + 60/15/25 train/val/test split per relation
    items: List[Dict[str, Any]] = []
    split_counts: Dict[str, Dict[str, int]] = {}
    for rid in sorted(RELATION_SPECS.keys()):
        rel_rows = by_rel[rid]
        perm = rng.permutation(len(rel_rows))
        rel_rows = [rel_rows[int(i)] for i in perm[:max_per_relation]]
        n = len(rel_rows)
        n_train = int(round(0.60 * n))
        n_val = int(round(0.15 * n))
        if n >= 5:
            n_val = max(1, n_val)
            n_train = min(n_train, n - n_val - 1)
        counts = {"train": 0, "val": 0, "test": 0}
        for idx, rec in enumerate(rel_rows):
            if idx < n_train:
                sp = "train"
            elif idx < n_train + n_val:
                sp = "val"
            else:
                sp = "test"
            counts[sp] += 1
            rec_out = dict(rec)
            rec_out["split"] = sp
            rec_out["id"] = len(items)
            items.append(rec_out)
        split_counts[rid] = counts

    # Assert zero subject overlap across splits
    split_subjs = {sp: set() for sp in ("train", "val", "test")}
    for it in items:
        split_subjs[it["split"]].add(norm_text(it["subject"]))
    assert split_subjs["train"].isdisjoint(split_subjs["val"]), "train/val subject leak!"
    assert split_subjs["train"].isdisjoint(split_subjs["test"]), "train/test subject leak!"
    assert split_subjs["val"].isdisjoint(split_subjs["test"]), "val/test subject leak!"

    # Strictly TRAIN-only per-relation candidate object vocabulary (P0-4 Row 11: zero test touch!)
    rel_vocab_train: Dict[str, List[str]] = {}
    for rid in sorted(RELATION_SPECS.keys()):
        objs = sorted({it["object"] for it in items if it["relation_id"] == rid and it["split"] == "train"})
        if tokenizers_for_filter:
            spec = RELATION_SPECS[rid]
            null_prompt = spec["primary"].format(spec["placeholder"])
            clean_objs = []
            for o in objs:
                ok = True
                for tok in tokenizers_for_filter.values():
                    try:
                        p_ids = tok(null_prompt, add_special_tokens=True)["input_ids"]
                        suf = tokenize_candidate_suffix(tok, null_prompt, p_ids, o)
                        if not suf:
                            ok = False
                            break
                    except Exception:
                        ok = False
                        break
                if ok:
                    clean_objs.append(o)
            objs = clean_objs
        rel_vocab_train[rid] = objs

    return {
        "study_version": STUDY_VERSION,
        "hf_revision": COUNTERFACT_HF_REVISION,
        "seed": seed,
        "max_per_relation": max_per_relation,
        "tokenizer_filtered": bool(tokenizers_for_filter),
        "n_total": len(items),
        "rejected_lexical_copy": rejected_lexical,
        "rejected_tokenizer_hygiene": rejected_tokenizer,
        "split_counts": split_counts,
        "rel_vocab_train": rel_vocab_train,
        "items": items,
    }


def _max_bipartite_derangement(
    ids: Sequence[int],
    objs: Sequence[str],
    rng: np.random.Generator,
) -> List[Tuple[int, int]]:
    """Deterministic randomized maximum bipartite matching producing a
    collision-free derangement: each item appears at most once as base and
    at most once as donor, with i != j and not answers_collide(o_i, o_j)."""
    m = len(ids)
    if m < 2:
        return []
    adj: List[List[int]] = []
    for u in range(m):
        nbrs = [v for v in range(m) if v != u and not answers_collide(objs[u], objs[v])]
        if nbrs:
            perm_n = rng.permutation(len(nbrs))
            nbrs = [nbrs[int(k)] for k in perm_n]
        adj.append(nbrs)

    match_r = [-1] * m
    match_l = [-1] * m

    # Fast greedy seed in random order first
    order = [int(k) for k in rng.permutation(m)]
    for u in order:
        for v in adj[u]:
            if match_r[v] == -1:
                match_r[v] = u
                match_l[u] = v
                break

    # Kuhn augmenting paths for any remaining unmatched vertices (iterative-safe recursion depth)
    sys_lim = sys.getrecursionlimit()
    if m + 100 > sys_lim:
        sys.setrecursionlimit(m + 200)

    def dfs(u: int, seen: List[bool]) -> bool:
        for v in adj[u]:
            if seen[v]:
                continue
            seen[v] = True
            if match_r[v] == -1 or dfs(match_r[v], seen):
                match_r[v] = u
                match_l[u] = v
                return True
        return False

    for u in order:
        if match_l[u] == -1:
            seen = [False] * m
            dfs(u, seen)

    pairs = [(int(ids[u]), int(ids[match_l[u]])) for u in range(m) if match_l[u] != -1]
    pairs.sort(key=lambda p: p[0])
    return pairs


def build_swap_pairs(
    items: Sequence[Dict[str, Any]],
    eligible_ids: Sequence[int],
    *,
    seed: int = SEED,
) -> List[Tuple[int, int]]:
    """Within-relation, within-split collision-free derangement (P0-3):
    every subject appears at most once as base and at most once as donor."""
    rng = np.random.default_rng(seed)
    by_rel_split: Dict[Tuple[str, str], List[int]] = collections.defaultdict(list)
    id_to_item = {it["id"]: it for it in items}
    for eid in sorted(set(eligible_ids)):
        it = id_to_item[eid]
        by_rel_split[(it["relation_id"], it["split"])].append(eid)

    pairs: List[Tuple[int, int]] = []
    for key in sorted(by_rel_split.keys()):
        ids = by_rel_split[key]
        objs = [id_to_item[i]["object"] for i in ids]
        pairs.extend(_max_bipartite_derangement(ids, objs, rng))

    bases = [p[0] for p in pairs]
    donors = [p[1] for p in pairs]
    assert len(set(bases)) == len(pairs), "Duplicate base subject in swap pairs!"
    assert len(set(donors)) == len(pairs), "Duplicate donor subject in swap pairs!"
    for i, j in pairs:
        assert i != j and not answers_collide(id_to_item[i]["object"], id_to_item[j]["object"])
    return pairs


# --------------------------------------------------------------------------- #
# Rank-Exact Partial-Isometry Procrustes, Cross-Fit GPA Hub & CSLS-ICP
# (P0-1, P0-2, P1-4, P1-6, P2)
# --------------------------------------------------------------------------- #

def l2_norm_rows(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.maximum(n, EPS)


@dataclass
class LinearRotationMap:
    """Rank-exact partial-isometry orthogonal Procrustes + scale/shell map A -> B."""
    mu_A: np.ndarray               # (d_A,)
    mu_B: np.ndarray               # (d_B,)
    V_A: np.ndarray                # (d_A, k_A) orthonormal columns (PCA or QR basis)
    V_B: np.ndarray                # (d_B, k_B) orthonormal columns (PCA or QR basis)
    R: np.ndarray                  # (k_B, k_A) partial isometry (zero on null space!)
    effective_rank: int            # rank r of R
    scale: float                   # ||Bp||_F / ||Ap @ R^T||_F (P0-1 exact!)
    r_centered_B: float            # mean ||Bp_i|| in projected B space (P2 exact!)
    r_full_B: float                # mean ||z_B|| in ambient B space
    mode: str = "global_s"         # "global_s" | "centered_shell" | "full_shell" | "unscaled"

    def transform(self, Z_A: np.ndarray, *, mode: Optional[str] = None) -> np.ndarray:
        m = mode or self.mode
        Ac = np.asarray(Z_A, dtype=np.float64) - self.mu_A[None, :]
        Ac_p = Ac @ self.V_A
        mapped = Ac_p @ self.R.T
        if m == "unscaled":
            out_c = mapped
        elif m == "global_s":
            out_c = self.scale * mapped
        elif m == "centered_shell":
            out_c = self.r_centered_B * l2_norm_rows(mapped)
        elif m == "full_shell":
            out_c = self.scale * mapped
        else:
            raise ValueError(f"Unknown transform mode: {m}")
        out = self.mu_B[None, :] + out_c @ self.V_B.T
        if m == "full_shell":
            out = self.r_full_B * l2_norm_rows(out)
        return out


def _thin_partial_isometry(
    Ap: np.ndarray,
    Bp: np.ndarray,
    *,
    sv_rtol: float = 1e-8,
    random_orthogonal_seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute exact rank-r partial isometry mapping Ap -> Bp via thin QR + N x N SVD.
    Returns (Qa, Qb, R_core, r) such that the linear operator in (Ap, Bp) coordinates is
    Qb @ R_core @ Qa.T, strictly zero on the orthogonal complement of the training span."""
    Qa, Ra = np.linalg.qr(Ap.T, mode="reduced")  # (p_a, k_a), (k_a, N)
    Qb, Rb = np.linalg.qr(Bp.T, mode="reduced")  # (p_b, k_b), (k_b, N)
    M_small = Rb @ Ra.T                           # (k_b, k_a)
    u, s, vt = np.linalg.svd(M_small, full_matrices=False)
    r = int(np.sum(s > s[0] * sv_rtol)) if (s.size > 0 and s[0] > 0.0) else 0
    if random_orthogonal_seed is not None:
        rng = np.random.default_rng(random_orthogonal_seed)
        G = rng.standard_normal(M_small.shape)
        ug, _, vtg = np.linalg.svd(G, full_matrices=False)
        R_core = ug[:, :r] @ vtg[:r, :]
    else:
        R_core = u[:, :r] @ vt[:r, :]
    return Qa, Qb, R_core, r


def fit_procrustes_map(
    Z_A: np.ndarray,
    Z_B: np.ndarray,
    *,
    D: Optional[int] = None,
    shuffle_seed: Optional[int] = None,
    random_orthogonal_seed: Optional[int] = None,
    unpaired_A: Optional[np.ndarray] = None,
    unpaired_B: Optional[np.ndarray] = None,
    sv_rtol: float = 1e-8,
) -> LinearRotationMap:
    """Fit rank-exact partial-isometry orthogonal Procrustes strictly on train anchors.
    - When D is None: uses thin QR + N x N SVD partial isometry (P0-1: zero arbitrary
      LAPACK null-space completion and 100x faster than dense d x d SVD).
    - When D is set: fits top-D PCA bases on (train_paired + optional train_unpaired),
      then applies thin QR partial isometry inside D so N < D is also null-space clean.
    """
    A = np.asarray(Z_A, dtype=np.float64)
    B = np.asarray(Z_B, dtype=np.float64)
    assert A.shape[0] == B.shape[0] and A.shape[0] >= 2

    if shuffle_seed is not None:
        rng = np.random.default_rng(shuffle_seed)
        B = B[rng.permutation(B.shape[0])]

    A_cov = np.vstack([A, np.asarray(unpaired_A, dtype=np.float64)]) if unpaired_A is not None else A
    B_cov = np.vstack([B, np.asarray(unpaired_B, dtype=np.float64)]) if unpaired_B is not None else B

    mu_A = A_cov.mean(axis=0)
    mu_B = B_cov.mean(axis=0)
    Ac = A - mu_A[None, :]
    Bc = B - mu_B[None, :]
    r_full_B = float(np.mean(np.linalg.norm(B, axis=1)))

    if D is not None:
        d_eff = min(int(D), A_cov.shape[0] - 1, B_cov.shape[0] - 1, A.shape[1], B.shape[1])
        assert d_eff >= 1
        _, _, VtA = np.linalg.svd(A_cov - mu_A[None, :], full_matrices=False)
        _, _, VtB = np.linalg.svd(B_cov - mu_B[None, :], full_matrices=False)
        V_A = VtA[:d_eff].T
        V_B = VtB[:d_eff].T
        Ap = Ac @ V_A
        Bp = Bc @ V_B
        Qa, Qb, R_core, r = _thin_partial_isometry(
            Ap, Bp, sv_rtol=sv_rtol, random_orthogonal_seed=random_orthogonal_seed
        )
        # Reconstruct R in the (V_A, V_B) PCA basis (d_eff x d_eff, strictly rank r)
        R = (Qb @ R_core) @ Qa.T
        Ap_for_scale = Ap
        Bp_for_scale = Bp
    else:
        Qa, Qb, R_core, r = _thin_partial_isometry(
            Ac, Bc, sv_rtol=sv_rtol, random_orthogonal_seed=random_orthogonal_seed
        )
        V_A = Qa
        V_B = Qb
        R = R_core
        Ap_for_scale = Ac @ V_A
        Bp_for_scale = Bc @ V_B

    # P0-1 exact scale from ||Ac R^T||_F, not ||Ac||_F!
    mapped_tr = Ap_for_scale @ R.T
    norm_mapped = float(np.linalg.norm(mapped_tr, ord="fro"))
    norm_B = float(np.linalg.norm(Bp_for_scale, ord="fro"))
    scale = norm_B / max(norm_mapped, EPS)
    # P2 exact projected centered radius
    r_centered_B = float(np.mean(np.linalg.norm(Bp_for_scale, axis=1)))

    return LinearRotationMap(
        mu_A=mu_A,
        mu_B=mu_B,
        V_A=V_A,
        V_B=V_B,
        R=R,
        effective_rank=r,
        scale=scale,
        r_centered_B=r_centered_B,
        r_full_B=r_full_B,
    )


@dataclass
class PlatonicHub:
    """Shared canonical coordinate chart built via Generalized Procrustes Analysis."""
    donor_names: List[str]
    D_hub: int
    mu: Dict[str, np.ndarray]
    V: Dict[str, np.ndarray]
    rms: Dict[str, float]
    R_to_hub: Dict[str, np.ndarray]   # (D_hub, D_hub)
    weights: Dict[str, float]
    gpa_residuals: List[float]

    def encode_single(self, name: str, Z: np.ndarray) -> np.ndarray:
        Zc = np.asarray(Z, dtype=np.float64) - self.mu[name][None, :]
        Zp = (Zc @ self.V[name]) / max(self.rms[name], EPS)
        return Zp @ self.R_to_hub[name].T

    def decode_to(self, name: str, H: np.ndarray) -> np.ndarray:
        """Inverse hub -> model space using ONLY model's own stored hub map."""
        Zp = (np.asarray(H, dtype=np.float64) @ self.R_to_hub[name]) * self.rms[name]
        return self.mu[name][None, :] + Zp @ self.V[name].T

    def centroid(self, Z_by_donor: Dict[str, np.ndarray], *, renorm: bool = False) -> np.ndarray:
        acc = None
        w_sum = 0.0
        for name in self.donor_names:
            if name not in Z_by_donor:
                continue
            w = self.weights[name]
            h = self.encode_single(name, Z_by_donor[name])
            acc = w * h if acc is None else acc + w * h
            w_sum += w
        assert acc is not None and w_sum > 0
        c = acc / w_sum
        if renorm:
            c = l2_norm_rows(c)
        return c


def fit_gpa_hub(
    Z_train_by_model: Dict[str, np.ndarray],
    *,
    D_hub: Optional[int] = None,
    weights: Optional[Dict[str, float]] = None,
    n_iters: int = 12,
    tol: float = 1e-6,
) -> PlatonicHub:
    """Fit an orthogonal Generalized Procrustes hub strictly on train anchors,
    logging per-iteration template convergence residuals (P2)."""
    names = sorted(Z_train_by_model.keys())
    N = Z_train_by_model[names[0]].shape[0]
    min_dim = min(Z_train_by_model[m].shape[1] for m in names)
    d_eff = min(D_hub if D_hub is not None else min_dim, min_dim, N - 1)
    assert d_eff >= 1

    if weights is None:
        w = {m: 1.0 / len(names) for m in names}
    else:
        tot = sum(max(float(weights[m]), 0.0) for m in names)
        w = {m: max(float(weights[m]), 0.0) / max(tot, EPS) for m in names}

    mu: Dict[str, np.ndarray] = {}
    V: Dict[str, np.ndarray] = {}
    rms: Dict[str, float] = {}
    X_norm: Dict[str, np.ndarray] = {}

    for m in names:
        Z = np.asarray(Z_train_by_model[m], dtype=np.float64)
        mu[m] = Z.mean(axis=0)
        Zc = Z - mu[m][None, :]
        _, _, Vt = np.linalg.svd(Zc, full_matrices=False)
        V[m] = Vt[:d_eff].T
        Zp = Zc @ V[m]
        rms[m] = float(np.linalg.norm(Zp, ord="fro") / math.sqrt(N))
        X_norm[m] = Zp / max(rms[m], EPS)

    template = X_norm[names[0]].copy()
    R_to_hub: Dict[str, np.ndarray] = {m: np.eye(d_eff) for m in names}
    residuals: List[float] = []
    for _ in range(n_iters):
        new_template = np.zeros_like(template)
        for m in names:
            M = template.T @ X_norm[m]
            U, _, Vt = np.linalg.svd(M, full_matrices=False)
            R = U @ Vt
            R_to_hub[m] = R
            new_template += w[m] * (X_norm[m] @ R.T)
        t_rms = float(np.linalg.norm(new_template, ord="fro") / math.sqrt(N))
        next_template = new_template / max(t_rms, EPS)
        delta = float(np.linalg.norm(next_template - template, ord="fro") / math.sqrt(N))
        residuals.append(delta)
        template = next_template
        if delta < tol:
            break

    return PlatonicHub(
        donor_names=names,
        D_hub=d_eff,
        mu=mu,
        V=V,
        rms=rms,
        R_to_hub=R_to_hub,
        weights=w,
        gpa_residuals=residuals,
    )


def _align_hub_frame_operator(hub_src: PlatonicHub, hub_ref: PlatonicHub) -> np.ndarray:
    """Align hub_src's arbitrary orthogonal frame into hub_ref's frame purely via
    their donor encoding operators (zero data rows touched, zero recipient touch!)."""
    assert hub_src.D_hub == hub_ref.D_hub
    D = hub_ref.D_hub
    M = np.zeros((D, D), dtype=np.float64)
    for d in hub_ref.donor_names:
        c = 1.0 / max(hub_ref.rms[d] * hub_src.rms[d], EPS)
        # L_ref @ L_src^T = c * R_ref @ (V_ref^T @ V_src) @ R_src^T
        M += c * (hub_ref.R_to_hub[d] @ (hub_ref.V[d].T @ hub_src.V[d]) @ hub_src.R_to_hub[d].T)
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def fit_crossfit_centroid_maps(
    donor_tr_dict: Dict[str, np.ndarray],
    Zb_tr: np.ndarray,
    *,
    D_hub: Optional[int],
    weights: Optional[Dict[str, float]] = None,
    k_folds: int = 5,
    shuffle_seed: Optional[int] = None,
) -> Tuple[PlatonicHub, LinearRotationMap, LinearRotationMap, np.ndarray]:
    """5-fold cross-fit leave-recipient-out GPA hub + C* -> B and B -> C* maps (P1-4).
    Each fold hub fits strictly on (k-1)/k of train_shared and encodes the held-out 1/k
    out-of-fold, aligned into hub_full's frame purely via operator-matrix Procrustes.
    Returns (hub_full, mp_c_to_B, mp_B_to_c, c_tr_oof)."""
    names = sorted(donor_tr_dict.keys())
    N = donor_tr_dict[names[0]].shape[0]
    min_dim = min(donor_tr_dict[m].shape[1] for m in names)
    # Stratified modulo-k folds (items in train_shared are ordered by relation)
    fold_train_min = N - ((N + k_folds - 1) // k_folds)
    d_cap = min(min_dim, fold_train_min - 1)
    d_eff = min(D_hub, d_cap) if D_hub is not None else d_cap
    assert d_eff >= 1

    hub_full = fit_gpa_hub(donor_tr_dict, D_hub=d_eff, weights=weights)
    c_oof = np.zeros((N, d_eff), dtype=np.float64)
    all_idx = np.arange(N)
    for f in range(k_folds):
        val_mask = (all_idx % k_folds) == f
        tr_mask = ~val_mask
        tr_dict = {d: donor_tr_dict[d][tr_mask] for d in names}
        va_dict = {d: donor_tr_dict[d][val_mask] for d in names}
        hub_f = fit_gpa_hub(tr_dict, D_hub=d_eff, weights=weights)
        Q_f = _align_hub_frame_operator(hub_f, hub_full)
        c_oof[val_mask] = hub_f.centroid(va_dict) @ Q_f.T

    mp_c_to_B = fit_procrustes_map(c_oof, Zb_tr, D=d_eff, shuffle_seed=shuffle_seed)
    mp_B_to_c = fit_procrustes_map(Zb_tr, c_oof, D=d_eff)
    return hub_full, mp_c_to_B, mp_B_to_c, c_oof


def _csls_targets(X: np.ndarray, Y: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """CSLS nearest targets in Y for each row of X (mitigates hubness)."""
    S = X @ Y.T  # (U_a, U_b)
    kk_x = min(k, S.shape[1])
    kk_y = min(k, S.shape[0])
    rx = np.mean(np.partition(S, -kk_x, axis=1)[:, -kk_x:], axis=1, keepdims=True)
    ry = np.mean(np.partition(S, -kk_y, axis=0)[-kk_y:, :], axis=0, keepdims=True)
    csls = 2.0 * S - rx - ry
    idx = np.argmax(csls, axis=1)
    cos_vals = S[np.arange(S.shape[0]), idx]
    return Y[idx], cos_vals


def fit_semisupervised_csls_icp(
    Z_A_paired: np.ndarray,
    Z_B_paired: np.ndarray,
    Z_A_unpaired: np.ndarray,
    Z_B_unpaired: np.ndarray,
    *,
    D: int = ICP_D_CAP,
    target_mode: str = "csls",        # "csls" | "nn" (cleanly factored!)
    use_legality: bool = True,        # anchor fidelity floor + step trust region (strictly R-dependent!)
    steps: int = ICP_STEPS,
    dt: float = ICP_DT,
    anchor_weight: float = ICP_ANCHOR_WEIGHT,
    csls_k: int = ICP_CSLS_K,
    anchor_drop_tol: float = ICP_ANCHOR_DROP_TOL,
    step_trust: float = ICP_STEP_TRUST,
) -> Tuple[LinearRotationMap, Dict[str, Any]]:
    """Anchor-Constrained CSLS-ICP Semi-Supervised Refinement on S^(D-1) (P0-2).

    Honestly labelled spherical tangent-step Iterative Closest Point (ICP) with
    anchored Procrustes (not coupled-oscillator Lohe dynamics).
    Separates target rule (`target_mode` in {'csls', 'nn'}) from legality gate
    (`use_legality` in {True, False}). When `use_legality=True`, every candidate
    rotation R_cand must satisfy BOTH:
      1. Paired-anchor cosine floor: mean(<norm(Ap R_cand^T), Bp>) >= (1 - anchor_drop_tol) * cos_anchor_0
      2. Step Frobenius trust region: ||R_cand - R_curr||_F / sqrt(D) <= step_trust
    Both criteria strictly depend on R_cand. Rejected steps halve unpaired weight & dt
    and cleanly revert X to Au @ R_curr^T.
    """
    assert target_mode in ("csls", "nn"), f"Invalid target_mode: {target_mode}"
    base = fit_procrustes_map(
        Z_A_paired, Z_B_paired, D=D,
        unpaired_A=Z_A_unpaired, unpaired_B=Z_B_unpaired,
    )
    D_eff = base.V_A.shape[1]
    Ap = l2_norm_rows((np.asarray(Z_A_paired, dtype=np.float64) - base.mu_A[None, :]) @ base.V_A)
    Bp = l2_norm_rows((np.asarray(Z_B_paired, dtype=np.float64) - base.mu_B[None, :]) @ base.V_B)
    Au = l2_norm_rows((np.asarray(Z_A_unpaired, dtype=np.float64) - base.mu_A[None, :]) @ base.V_A)
    Bu = l2_norm_rows((np.asarray(Z_B_unpaired, dtype=np.float64) - base.mu_B[None, :]) @ base.V_B)

    R_0 = base.R.copy()
    R_curr = R_0.copy()

    def _anchor_cos(R_mat: np.ndarray) -> float:
        proj = Ap @ R_mat.T
        norms = np.linalg.norm(proj, axis=1, keepdims=True)
        # If any row vanished (shouldn't on paired anchors), treat cosine as 0
        unit = np.where(norms > EPS, proj / np.maximum(norms, EPS), 0.0)
        return float(np.mean(np.sum(unit * Bp, axis=1)))

    def _targets(X_in: np.ndarray) -> np.ndarray:
        if target_mode == "csls":
            T, _ = _csls_targets(X_in, Bu, k=csls_k)
            return T
        S = X_in @ Bu.T
        return Bu[np.argmax(S, axis=1)]

    cos_anchor_0 = _anchor_cos(R_0)
    cos_floor = (1.0 - anchor_drop_tol) * cos_anchor_0
    X = l2_norm_rows(Au @ R_curr.T)

    accepted = 0
    legality_rejects = 0

    for _ in range(steps):
        T = _targets(X)
        dots = np.sum(T * X, axis=1, keepdims=True)
        V = T - dots * X

        dt_try = float(dt)
        wu_try = 1.0 - float(anchor_weight)
        step_ok = False
        for _bt in range(6):
            X_trial = l2_norm_rows(X + dt_try * V)
            wp = (1.0 - wu_try) / max(Ap.shape[0], 1)
            wu = wu_try / max(Au.shape[0], 1)
            M = wp * (Bp.T @ Ap) + wu * (X_trial.T @ Au)
            u_s, s_s, vt_s = np.linalg.svd(M, full_matrices=False)
            r_s = int(np.sum(s_s > s_s[0] * 1e-8)) if (s_s.size > 0 and s_s[0] > 0.0) else 0
            R_cand = u_s[:, :r_s] @ vt_s[:r_s, :]

            if use_legality:
                cos_c = _anchor_cos(R_cand)
                # Opus R2 N1 fix: active row-space trust norm P_curr = R_curr^T R_curr
                # Exempts initial null-space rank completion while strictly bounding
                # movement on all already-determined directions (equals full Frobenius once full rank!).
                P_curr = R_curr.T @ R_curr
                r_curr = max(float(np.trace(P_curr)), 1.0)
                step_frob = float(np.linalg.norm((R_cand - R_curr) @ P_curr, ord="fro") / math.sqrt(r_curr))
                if cos_c < cos_floor - 1e-12 or step_frob > step_trust + 1e-12:
                    legality_rejects += 1
                    dt_try *= 0.5
                    wu_try *= 0.5
                    continue

            R_curr = R_cand
            X = l2_norm_rows(Au @ R_curr.T)
            accepted += 1
            step_ok = True
            break

        if not step_ok:
            # Clean revert to current accepted rotation
            X = l2_norm_rows(Au @ R_curr.T)
            break

    # P0-1 exact scale from ||Ap_raw @ R_curr^T||_F
    Ap_raw = (np.asarray(Z_A_paired, dtype=np.float64) - base.mu_A[None, :]) @ base.V_A
    Bp_raw = (np.asarray(Z_B_paired, dtype=np.float64) - base.mu_B[None, :]) @ base.V_B
    mapped_p = Ap_raw @ R_curr.T
    scale = float(np.linalg.norm(Bp_raw, "fro") / max(np.linalg.norm(mapped_p, "fro"), EPS))
    sv_final = np.linalg.svd(R_curr, compute_uv=False)
    r_final = int(np.sum(sv_final > 1e-6))

    polished = LinearRotationMap(
        mu_A=base.mu_A,
        mu_B=base.mu_B,
        V_A=base.V_A,
        V_B=base.V_B,
        R=R_curr,
        effective_rank=r_final,
        scale=scale,
        r_centered_B=base.r_centered_B,
        r_full_B=base.r_full_B,
    )
    tele = {
        "target_mode": target_mode,
        "use_legality": use_legality,
        "D_eff": D_eff,
        "steps_accepted": accepted,
        "legality_rejects": legality_rejects,
        "cos_anchor_0": cos_anchor_0,
        "cos_floor": cos_floor,
        "cos_anchor_final": _anchor_cos(R_curr),
        "frob_move_from_R0": float(np.linalg.norm(R_curr - R_0, ord="fro") / math.sqrt(D_eff)),
    }
    return polished, tele


# --------------------------------------------------------------------------- #
# Metrics & Cluster-Corrected Statistical Tests (P0-3, P0-4, P1-8)
# --------------------------------------------------------------------------- #

def paired_retrieval_top1(Z_pred: np.ndarray, Z_true: np.ndarray) -> float:
    P = l2_norm_rows(Z_pred)
    T = l2_norm_rows(Z_true)
    S = P @ T.T
    preds = np.argmax(S, axis=1)
    return float(np.mean(preds == np.arange(S.shape[0])))


def mknn_at_k(Z_A: np.ndarray, Z_B: np.ndarray, k: int = 10) -> float:
    A = l2_norm_rows(Z_A - Z_A.mean(0, keepdims=True))
    B = l2_norm_rows(Z_B - Z_B.mean(0, keepdims=True))
    SA = A @ A.T
    SB = B @ B.T
    np.fill_diagonal(SA, -np.inf)
    np.fill_diagonal(SB, -np.inf)
    kk = min(k, A.shape[0] - 1)
    nnA = np.argpartition(SA, -kk, axis=1)[:, -kk:]
    nnB = np.argpartition(SB, -kk, axis=1)[:, -kk:]
    ov = [len(set(nnA[i]).intersection(set(nnB[i]))) / kk for i in range(A.shape[0])]
    return float(np.mean(ov))


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact rank-based AUROC handling ties via midranks."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n1 = int(np.sum(y == 1))
    n0 = int(np.sum(y == 0))
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s[order[j]] == s[order[i]]:
            j += 1
        mid = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = mid
        i = j
    sum_ranks_pos = float(np.sum(ranks[y == 1]))
    return (sum_ranks_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def exact_mcnemar_p(a_hits: np.ndarray, b_hits: np.ndarray) -> Dict[str, Any]:
    """Exact two-sided binomial McNemar p-value on paired binary arrays (within ONE recipient)."""
    a = np.asarray(a_hits, dtype=np.float64)
    b = np.asarray(b_hits, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    ai = a[valid].astype(np.int64)
    bi = b[valid].astype(np.int64)
    a_only = int(np.sum((ai == 1) & (bi == 0)))
    b_only = int(np.sum((ai == 0) & (bi == 1)))
    n = a_only + b_only
    if n == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        log2n = -n * math.log(2.0)
        tail = sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log2n) for i in range(k + 1))
        p = min(1.0, 2.0 * tail)
    return {"n_valid": int(valid.sum()), "a_only": a_only, "b_only": b_only, "p_two_sided": float(p)}


def per_recipient_mcnemar_stouffer(
    hits_a_by_recip: Dict[str, Sequence[float]],
    hits_b_by_recip: Dict[str, Sequence[float]],
) -> Dict[str, Any]:
    """Valid per-recipient exact McNemar combined via Stouffer's signed z-method (P0-3)."""
    nd = statistics.NormalDist()
    per_r: Dict[str, Any] = {}
    zs: List[float] = []
    for r in sorted(hits_a_by_recip.keys()):
        mc = exact_mcnemar_p(np.array(hits_a_by_recip[r], dtype=np.float64), np.array(hits_b_by_recip[r], dtype=np.float64))
        per_r[r] = mc
        p = max(1e-15, min(1.0, mc["p_two_sided"]))
        if mc["a_only"] == mc["b_only"]:
            z = 0.0
        else:
            sign = 1.0 if mc["a_only"] > mc["b_only"] else -1.0
            z = sign * nd.inv_cdf(1.0 - p / 2.0)
        zs.append(z)
    if not zs:
        return {"per_recipient": per_r, "stouffer_z": 0.0, "stouffer_p_two_sided": 1.0, "stouffer_p_greater": 0.5}
    z_comb = float(sum(zs) / math.sqrt(len(zs)))
    p_greater = float(1.0 - nd.cdf(z_comb))
    p_two = float(min(1.0, 2.0 * min(p_greater, 1.0 - p_greater)))
    return {
        "per_recipient": per_r,
        "stouffer_z": z_comb,
        "stouffer_p_two_sided": p_two,
        "stouffer_p_greater": p_greater,
    }


def cluster_bootstrap_diff(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    alternative: str = "greater",   # "greater" | "less" | "two-sided"
    margin: float = 0.0,
    n_boot: int = 5000,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Cluster-resampled bootstrap for mean(a - b) vs margin (P0-3).
    Resamples unique cluster_ids (pair index k or subject ID s) with replacement,
    carrying all observations belonging to each sampled cluster together."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    cid = np.asarray(cluster_ids)
    valid = np.isfinite(a) & np.isfinite(b)
    a, b, cid = a[valid], b[valid], cid[valid]
    n_obs = len(a)
    if n_obs == 0:
        return {
            "n_obs": 0, "n_clusters": 0, "mean_a": float("nan"), "mean_b": float("nan"),
            "diff": float("nan"), "ci95": [float("nan"), float("nan")],
            "upper95": float("nan"), "lower95": float("nan"),
            "margin": margin, "alternative": alternative, "p_value": 1.0,
        }

    uniq_c, inv = np.unique(cid, return_inverse=True)
    C = len(uniq_c)
    sum_d = np.bincount(inv, weights=(a - b), minlength=C)
    cnt = np.bincount(inv, minlength=C).astype(np.float64)

    obs = float(np.mean(a - b))
    rng = np.random.default_rng(seed)
    # Chunked vectorization to bound peak RAM even for large C
    boot_means = np.empty(n_boot, dtype=np.float64)
    chunk = 500
    for s0 in range(0, n_boot, chunk):
        e0 = min(n_boot, s0 + chunk)
        idx = rng.integers(0, C, size=(e0 - s0, C))
        num = sum_d[idx].sum(axis=1)
        den = cnt[idx].sum(axis=1)
        boot_means[s0:e0] = num / np.maximum(den, 1.0)

    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    lo95, hi95 = np.percentile(boot_means, [5.0, 95.0])
    p_le = float((np.sum(boot_means <= margin) + 1.0) / (n_boot + 1.0))
    p_ge = float((np.sum(boot_means >= margin) + 1.0) / (n_boot + 1.0))
    if alternative == "greater":
        p_val = p_le
    elif alternative == "less":
        p_val = p_ge
    elif alternative == "two-sided":
        p_val = min(1.0, 2.0 * min(p_le, p_ge))
    else:
        raise ValueError(f"Unknown alternative: {alternative}")

    return {
        "n_obs": n_obs,
        "n_clusters": C,
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "diff": obs,
        "ci95": [float(lo), float(hi)],
        "lower95": float(lo95),
        "upper95": float(hi95),
        "margin": float(margin),
        "alternative": alternative,
        "p_value": float(p_val),
    }


def _fast_weighted_auroc(g_inv: np.ndarray, G: int, y: np.ndarray, w: np.ndarray) -> float:
    """Exact tie-safe weighted midrank AUROC using pre-sorted unique score group IDs (N11)."""
    w_grp = np.bincount(g_inv, weights=w, minlength=G)
    w_pos = np.bincount(g_inv, weights=w * y, minlength=G)
    n1 = float(w_pos.sum())
    n0 = float(w_grp.sum()) - n1
    if n1 <= 0.0 or n0 <= 0.0:
        return float("nan")
    cum_before = np.cumsum(w_grp) - w_grp
    sum_ranks_pos = float(np.sum(w_pos * (cum_before + 0.5 * (w_grp + 1.0))))
    return (sum_ranks_pos - n1 * (n1 + 1.0) / 2.0) / (n1 * n0)


def cluster_bootstrap_macro_auroc_diff(
    per_recip_records: Dict[str, Dict[str, Any]],
    *,
    baseline_key: str = "score_neg_entropy",
    baseline_mode: str = "oracle",    # "oracle" (max(AUC, 1-AUC)) | "val_signed"
    val_sign_key: str = "val_ent_sign",
    min_donors_filter: Optional[int] = None,
    n_boot: int = 5000,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Fast vectorized subject-ID cluster bootstrap for macro-mean per-recipient AUROC
    difference (hub_cos [fixed positive direction] minus baseline [oracle or val-signed]) (P1-8, N11)."""
    filtered: Dict[str, Dict[str, Any]] = {}
    for r, rec in sorted(per_recip_records.items()):
        mids = rec.get("miss_ids", [])
        if not mids:
            continue
        if min_donors_filter is not None and "n_donors_recalled" in rec:
            keep = [idx for idx, nd in enumerate(rec["n_donors_recalled"]) if int(nd) >= min_donors_filter]
        else:
            keep = list(range(len(mids)))
        if not keep:
            continue
        filtered[r] = {
            "miss_ids": [int(mids[i]) for i in keep],
            "labels": np.asarray([rec["labels_is_dm"][i] for i in keep], dtype=np.float64),
            "sh": np.asarray([rec["score_hub_cos"][i] for i in keep], dtype=np.float64),
            "sb": np.asarray([rec[baseline_key][i] for i in keep], dtype=np.float64),
            "vsign": float(rec.get(val_sign_key, 1.0)),
        }

    all_subjs = sorted({sid for rec in filtered.values() for sid in rec["miss_ids"]})
    if not all_subjs:
        return {"n_clusters": 0, "macro_auc_hub": float("nan"), "macro_auc_base": float("nan"), "diff": float("nan"), "ci95": [float("nan"), float("nan")], "p_value": 1.0, "per_recipient": {}}

    subj_to_c = {s: idx for idx, s in enumerate(all_subjs)}
    C = len(all_subjs)

    # Precompute unique-score tie groups and cluster-index arrays ONCE per recipient (100x faster!)
    recip_pre: Dict[str, Tuple[np.ndarray, np.ndarray, int, np.ndarray, int, np.ndarray]] = {}
    per_recip_obs: Dict[str, Dict[str, float]] = {}
    obs_hubs, obs_bases, obs_diffs = [], [], []
    for r, rec in filtered.items():
        lbl = rec["labels"]
        sh = rec["sh"]
        sb = rec["sb"]
        vsign = rec["vsign"]
        sb_eff = sb if baseline_mode == "oracle" else (vsign * sb)
        uniq_h, gh_inv = np.unique(sh, return_inverse=True)
        uniq_b, gb_inv = np.unique(sb_eff, return_inverse=True)
        Gh, Gb = len(uniq_h), len(uniq_b)
        w1 = np.ones(len(lbl), dtype=np.float64)
        auc_h = _fast_weighted_auroc(gh_inv, Gh, lbl, w1)
        auc_b_raw = _fast_weighted_auroc(gb_inv, Gb, lbl, w1)
        auc_b = (max(auc_b_raw, 1.0 - auc_b_raw) if math.isfinite(auc_b_raw) else float("nan")) if baseline_mode == "oracle" else auc_b_raw
        per_recip_obs[r] = {"n": len(lbl), "n_dm": int(lbl.sum()), "auc_hub": float(auc_h), "auc_base": float(auc_b), "diff": float(auc_h - auc_b)}
        if math.isfinite(auc_h) and math.isfinite(auc_b):
            obs_hubs.append(auc_h)
            obs_bases.append(auc_b)
            obs_diffs.append(auc_h - auc_b)
        c_idx = np.array([subj_to_c[s] for s in rec["miss_ids"]], dtype=np.int64)
        recip_pre[r] = (c_idx, gh_inv, Gh, gb_inv, Gb, lbl)

    if not obs_diffs:
        return {"n_clusters": C, "macro_auc_hub": float("nan"), "macro_auc_base": float("nan"), "diff": float("nan"), "ci95": [float("nan"), float("nan")], "p_value": 1.0, "per_recipient": per_recip_obs}

    obs_diff = float(np.mean(obs_diffs))
    rng = np.random.default_rng(seed)
    boot_diffs = []
    for _ in range(n_boot):
        c_counts = np.bincount(rng.integers(0, C, size=C), minlength=C).astype(np.float64)
        r_diffs = []
        for _r, (c_idx, gh_inv, Gh, gb_inv, Gb, lbl) in recip_pre.items():
            w = c_counts[c_idx]
            if w.sum() < 2.0:
                continue
            ah = _fast_weighted_auroc(gh_inv, Gh, lbl, w)
            if not math.isfinite(ah):
                continue
            ab_raw = _fast_weighted_auroc(gb_inv, Gb, lbl, w)
            ab = max(ab_raw, 1.0 - ab_raw) if baseline_mode == "oracle" else ab_raw
            r_diffs.append(ah - ab)
        if r_diffs:
            boot_diffs.append(float(np.mean(r_diffs)))

    arr = np.asarray(boot_diffs, dtype=np.float64)
    if arr.size == 0:
        return {"n_clusters": C, "macro_auc_hub": float(np.mean(obs_hubs)), "macro_auc_base": float(np.mean(obs_bases)), "diff": obs_diff, "ci95": [float("nan"), float("nan")], "p_value": 1.0, "per_recipient": per_recip_obs}
    lo, hi = np.percentile(arr, [2.5, 97.5])
    p_greater = float((np.sum(arr <= 0.0) + 1.0) / (arr.size + 1.0))
    return {
        "n_clusters": C,
        "baseline_key": baseline_key,
        "baseline_mode": baseline_mode,
        "min_donors_filter": min_donors_filter,
        "macro_auc_hub": float(np.mean(obs_hubs)),
        "macro_auc_base": float(np.mean(obs_bases)),
        "diff": obs_diff,
        "ci95": [float(lo), float(hi)],
        "p_value": p_greater,
        "per_recipient": per_recip_obs,
    }


def holm_bonferroni(p_map: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: (1.0 if math.isnan(kv[1]) else kv[1]))
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        pv = 1.0 if math.isnan(p) else float(p)
        val = min(1.0, pv * (m - rank))
        running_max = max(running_max, val)
        adj[k] = float(running_max)
    return adj


def pearson_and_spearman(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    v = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[v], ya[v]
    if len(xa) < 3 or np.std(xa) < EPS or np.std(ya) < EPS:
        return {"n": int(len(xa)), "pearson_r": float("nan"), "spearman_rho": float("nan")}
    pr = float(np.corrcoef(xa, ya)[0, 1])

    def _ranks(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a)
        r = np.empty_like(a)
        i = 0
        while i < len(a):
            j = i + 1
            while j < len(a) and a[order[j]] == a[order[i]]:
                j += 1
            r[order[i:j]] = 0.5 * (i + j - 1)
            i = j
        return r

    sr = float(np.corrcoef(_ranks(xa), _ranks(ya))[0, 1])
    return {"n": int(len(xa)), "pearson_r": pr, "spearman_rho": sr}


def triangle_closure_metrics(
    Z_a: np.ndarray, Z_b: np.ndarray, Z_c: np.ndarray, D: int
) -> Dict[str, Any]:
    """Independently-fit pairwise orthogonal rotations in common D-dim PCA chart
    and compute matrix closure residual ||R_ca R_bc R_ab - I||_F / sqrt(D)."""
    d_cap = min(D, Z_a.shape[0] - 1, Z_a.shape[1], Z_b.shape[1], Z_c.shape[1])
    mab = fit_procrustes_map(Z_a, Z_b, D=d_cap)
    mbc = fit_procrustes_map(Z_b, Z_c, D=d_cap)
    mca = fit_procrustes_map(Z_c, Z_a, D=d_cap)
    loop = mca.R @ mbc.R @ mab.R
    d = loop.shape[0]
    frob = float(np.linalg.norm(loop - np.eye(d), ord="fro") / math.sqrt(d))
    cos_eff = float(np.clip(np.trace(loop) / d, -1.0, 1.0))
    angle_deg = float(math.degrees(math.acos(cos_eff)))
    return {"frob_residual": frob, "eff_angle_deg": angle_deg, "D_requested": D, "D_actual": d}


def decide_confirmatory(stats: Dict[str, Any], gate_info: Dict[str, Any]) -> Dict[str, Any]:
    """Programmatic pre-registered decision & kill-rule engine (P0-4)."""
    holm = stats["holm_adjusted_p"]
    alpha = 0.05
    out: Dict[str, Any] = {}

    # H1: Centroid > mean single donor (matched ell_B_star, matched val D budget)
    h1 = stats["H1_centroid_vs_mean_donor"]
    h1_pass = bool(math.isfinite(h1["diff"]) and h1["diff"] > 0.0 and holm["H1"] < alpha)
    out["H1"] = {
        "passed": h1_pass,
        "killed": not h1_pass,
        "holm_p": holm["H1"],
        "diff": h1["diff"],
        "verdict": "PASS" if h1_pass else "RETIRED",
        "reason": "C* beats mean single donor" if h1_pass else "C* did not significantly beat mean single donor",
    }

    # H2: Centroid > mean single donor on dark memories
    h2 = stats["H2_dm_centroid_vs_mean_donor"]
    h2_underpowered = gate_info.get("H2_power_status") == "underpowered_exploratory"
    h2_sig = bool(math.isfinite(h2["diff"]) and h2["diff"] > 0.0 and holm["H2"] < alpha)
    out["H2"] = {
        "passed": h2_sig and (not h2_underpowered),
        "exploratory_only": h2_underpowered,
        "killed": not h2_sig,
        "holm_p": holm["H2"],
        "diff": h2["diff"],
        "verdict": ("EXPLORATORY_SIG" if h2_sig else "EXPLORATORY_NULL") if h2_underpowered else ("PASS" if h2_sig else "RETIRED"),
        "reason": "Pre-eval gate flagged H2 underpowered (<150 pooled DM)" if h2_underpowered else ("C* beats mean donor on DM" if h2_sig else "No significant DM gain"),
    }

    # H3: O(M) hub non-inferiority (upper 95% drop <= 0.02 via Holm AND median_retention >= 0.95; kill < 0.90)
    h3 = stats["H3_hub_vs_direct_noninferiority"]
    med_ret = h3["median_retention"]
    h3_pass = bool(holm["H3"] < alpha and math.isfinite(med_ret) and med_ret >= 0.95)
    h3_kill = bool((not math.isfinite(med_ret)) or med_ret < 0.90)
    out["H3"] = {
        "passed": h3_pass,
        "killed": h3_kill,
        "holm_p": holm["H3"],
        "mean_drop_dir_minus_hub": h3["diff"],
        "upper95_drop": h3["upper95"],
        "median_retention": med_ret,
        "verdict": "PASS" if h3_pass else ("KILLED" if h3_kill else "INCONCLUSIVE"),
        "reason": "Non-inferior within 2pp & >=95% median retention" if h3_pass else ("Median retention < 0.90" if h3_kill else "Did not meet full NI + 95% retention bar"),
    }

    # H4: LORFO > shuffled AND >= 50% of anchor-matched in-domain
    h4 = stats["H4_lorfo_vs_shuffled"]
    ret_in = h4["lorfo_retention_of_matched_indom"]
    h4_pass = bool(math.isfinite(h4["diff"]) and h4["diff"] > 0.0 and holm["H4"] < alpha and math.isfinite(ret_in) and ret_in >= 0.50)
    out["H4"] = {
        "passed": h4_pass,
        "killed": not h4_pass,
        "holm_p": holm["H4"],
        "diff": h4["diff"],
        "retention_of_matched_indom": ret_in,
        "verdict": "PASS" if h4_pass else "RETIRED",
        "reason": "LORFO beats shuffled null & retains >=50% of anchor-matched in-domain" if h4_pass else "LORFO failed null or <50% retention",
    }

    # H5: Two-sided discovery (per-fold D* vs maximal-rank partial isometry on LORFO)
    h5 = stats["H5_lorfo_dstar_vs_maxrank"]
    h5_sig = bool(math.isfinite(h5["diff"]) and holm["H5"] < alpha)
    direction_h5 = "dstar_wins" if (h5_sig and h5["diff"] > 0) else ("maxrank_wins" if (h5_sig and h5["diff"] < 0) else "tie_no_sig_diff")
    out["H5"] = {
        "passed": h5_sig,
        "killed": False,
        "direction": direction_h5,
        "holm_p": holm["H5"],
        "diff": h5["diff"],
        "verdict": direction_h5.upper(),
        "reason": f"Two-sided LORFO rank test: {direction_h5}",
    }

    # H6a & H6b: Embedder -> LLM (subject-only & contextualized, >= 5% floor + beats shuffled)
    h6a = stats["H6a_emb_subject_vs_shuffled"]
    h6b = stats["H6b_emb_context_vs_shuffled"]
    h6a_pass = bool(math.isfinite(h6a["diff"]) and h6a["diff"] > 0.0 and holm["H6a"] < alpha and h6a["mean_a"] >= 0.05)
    h6b_pass = bool(math.isfinite(h6b["diff"]) and h6b["diff"] > 0.0 and holm["H6b"] < alpha and h6b["mean_a"] >= 0.05)
    out["H6a"] = {
        "passed": h6a_pass, "killed": not h6a_pass, "holm_p": holm["H6a"],
        "acc": h6a["mean_a"], "diff": h6a["diff"], "verdict": "PASS" if h6a_pass else "FAIL",
    }
    out["H6b"] = {
        "passed": h6b_pass, "killed": not h6b_pass, "holm_p": holm["H6b"],
        "acc": h6b["mean_a"], "diff": h6b["diff"], "verdict": "PASS" if h6b_pass else "FAIL",
    }
    out["H6_overall_claim"] = {
        "passed": h6a_pass or h6b_pass,
        "retired": (not h6a_pass) and (not h6b_pass),
        "verdict": "PASS" if (h6a_pass or h6b_pass) else "RETIRED",
    }

    # H7: Hub-space cosine AUROC > conservative oracle-direction entropy AUROC
    h7 = stats["H7_dm_detector_hub_vs_oracle_entropy"]
    h7_pass = bool(math.isfinite(h7["diff"]) and h7["diff"] > 0.0 and holm["H7"] < alpha)
    out["H7"] = {
        "passed": h7_pass, "killed": not h7_pass, "holm_p": holm["H7"],
        "diff": h7["diff"], "verdict": "PASS" if h7_pass else "RETIRED",
    }

    # H8: Anchor-constrained CSLS-ICP > raw N=128 on disjoint unpaired clouds (with N1 degeneracy flag!)
    h8 = stats["H8_csls_icp_vs_raw128"]
    h8_skipped = bool(h8.get("skipped_underpowered", False))
    h8_degen = bool(h8.get("degenerate_zero_steps", False))
    h8_pass = (not h8_skipped) and (not h8_degen) and bool(math.isfinite(h8["diff"]) and h8["diff"] > 0.0 and holm["H8"] < alpha)
    out["H8"] = {
        "passed": h8_pass,
        "skipped_underpowered": h8_skipped,
        "degenerate_zero_steps": h8_degen,
        "killed": (not h8_skipped) and (not h8_degen) and (not h8_pass),
        "holm_p": holm["H8"],
        "diff": h8["diff"],
        "verdict": "SKIPPED_UNDERPOWERED" if h8_skipped else ("DEGENERATE" if h8_degen else ("PASS" if h8_pass else "NULL_NO_GAIN")),
    }
    return out


# --------------------------------------------------------------------------- #
# GPU Extraction & Causal Swapping (PyTorch + HF transformers 5.x)
# --------------------------------------------------------------------------- #

def candidate_layers_for_depth(num_layers: int) -> List[int]:
    return sorted({max(0, min(num_layers - 1, int(round(f * num_layers)))) for f in CANDIDATE_DEPTH_FRACS})


def locate_subject_last_token(tokenizer: Any, template: str, subject: str) -> Tuple[List[int], int]:
    """Template-exact subject token localization (P2: uses template.index('{}'),
    asserts last_tok < len(ids) - 1 and offsets[last_tok][1] <= char_end)."""
    char_start = template.index("{}")
    prompt = template.format(subject)
    char_end = char_start + len(subject)
    enc = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=True)
    input_ids: List[int] = enc["input_ids"]
    offsets: List[Tuple[int, int]] = enc["offset_mapping"]
    overlapping = [
        idx for idx, (s, e) in enumerate(offsets)
        if e > s and s < char_end and e > char_start
    ]
    if not overlapping:
        raise RuntimeError(f"No overlapping tokens for {subject!r} in {prompt!r} (offsets={offsets})")
    last_tok = overlapping[-1]
    assert last_tok < len(input_ids) - 1, f"Subject ends at final token in {prompt!r} (last_tok={last_tok}, len={len(input_ids)})"
    assert offsets[last_tok][1] <= char_end, (
        f"Subject last token merges past char_end ({offsets[last_tok]} > {char_end}) in {prompt!r}"
    )
    return input_ids, last_tok


def tokenize_candidate_suffix(tokenizer: Any, prompt: str, p_ids: List[int], candidate: str) -> List[int]:
    """Jointly tokenize `prompt + ' ' + candidate` and assert exact prefix preservation (P1-2).
    Fixes SentencePiece legacy dummy-space bug."""
    full_ids: List[int] = tokenizer(prompt + " " + candidate, add_special_tokens=True)["input_ids"]
    p_len = len(p_ids)
    assert len(full_ids) > p_len and full_ids[:p_len] == p_ids, (
        f"Candidate prefix mismatch for prompt={prompt!r}, cand={candidate!r}: "
        f"p_ids[-3:]={p_ids[-3:]}, full[:p_len][-3:]={full_ids[:p_len][-3:]}"
    )
    return full_ids[p_len:]


def left_pad_batch(
    seqs: Sequence[List[int]],
    subj_indices: Sequence[int],
    pad_id: int,
) -> Tuple[Any, Any, Any, List[int]]:
    """Left-pad a batch and construct explicit position_ids matching generate() (P2)."""
    import torch
    max_len = max(len(s) for s in seqs)
    B = len(seqs)
    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((B, max_len), dtype=torch.long)
    shifted_idx: List[int] = []
    for b, (s, si) in enumerate(zip(seqs, subj_indices)):
        pad_len = max_len - len(s)
        input_ids[b, pad_len:] = torch.tensor(s, dtype=torch.long)
        attn_mask[b, pad_len:] = 1
        shifted_idx.append(pad_len + si)
    position_ids = attn_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attn_mask == 0, 0)
    return input_ids, attn_mask, position_ids, shifted_idx


def _extract_hidden_from_output(output: Any) -> Any:
    return output[0] if isinstance(output, tuple) else output


def _replace_hidden_in_output(output: Any, new_hidden: Any) -> Any:
    if isinstance(output, tuple):
        return (new_hidden,) + output[1:]
    return new_hidden


def _resolve_generate_kwargs(model: Any, tokenizer: Any) -> Dict[str, Any]:
    """Probe accepted generate() kwargs ONCE at model load so _greedy_generate never
    retries inside a swap hook (Opus R2 N6)."""
    import torch
    dummy = tokenizer("Hello", return_tensors="pt", add_special_tokens=True)
    inp, mk = dummy["input_ids"].cuda(), dummy["attention_mask"].cuda()
    base = {
        "input_ids": inp,
        "attention_mask": mk,
        "max_new_tokens": 1,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id,
    }
    with torch.no_grad():
        for extra in (
            {"cache_implementation": "dynamic", "disable_compile": True},
            {"cache_implementation": "dynamic"},
            {},
        ):
            try:
                _ = model.generate(**base, **extra)
                return extra
            except (TypeError, ValueError):
                continue
    return {}


def _load_causal_lm(repo_id: str) -> Tuple[Any, Any]:
    """Load tokenizer + BF16 model, forcing eager attention on Gemma-2 for softcapping (P2)
    and resolving generate() kwargs once outside any hook (N6)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(repo_id, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    kwargs: Dict[str, Any] = {"dtype": torch.bfloat16, "device_map": "cuda"}
    if "gemma" in repo_id.lower():
        kwargs["attn_implementation"] = "eager"
    model = AutoModelForCausalLM.from_pretrained(repo_id, **kwargs)
    model.eval()
    model._platonic_gen_extra = _resolve_generate_kwargs(model, tokenizer)
    print(f"  [generate kwargs resolved] {repo_id}: {model._platonic_gen_extra}", flush=True)
    return model, tokenizer


def _greedy_generate(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    *,
    max_new_tokens: int,
    pad_token_id: int,
) -> Any:
    """Single-shot greedy generate using pre-verified kwargs (zero retry inside swap hooks, N6)."""
    extra = getattr(model, "_platonic_gen_extra", {})
    return model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
        pad_token_id=pad_token_id,
        **extra,
    )


def verify_hook_mechanics(
    model: Any,
    tokenizer: Any,
    seqs: Sequence[List[int]],
    subj_idxs: Sequence[int],
    mid_layer: int,
    model_key: str,
) -> None:
    """Strict 3-part hook verification (P1-11):
    1. Identity injection: asserts hook fired AND max_logit_diff < 1e-2.
    2. Non-identity permuted injection: asserts hook fired AND max_logit_diff > 0.1.
    3. Exact write-readback: injects probe vector v and asserts hidden_states[ell+1] == v."""
    import torch

    with torch.no_grad():
        s_ids, s_mask, s_pos, s_si = left_pad_batch(seqs[:4], subj_idxs[:4], tokenizer.pad_token_id)
        s_ids, s_mask, s_pos = s_ids.cuda(), s_mask.cuda(), s_pos.cuda()
        plen = s_ids.shape[1]
        base_out = model(
            input_ids=s_ids, attention_mask=s_mask, position_ids=s_pos,
            output_hidden_states=True, use_cache=False,
        )
        extracted_mid = base_out.hidden_states[mid_layer + 1][
            torch.arange(4, device="cuda"), torch.tensor(s_si, device="cuda")
        ].clone()

        # 1) Identity check
        fired_id = [False]
        def _id_hook(_mod, _inp, output):
            h = _extract_hidden_from_output(output)
            if (not fired_id[0]) and h.shape[1] == plen:
                fired_id[0] = True
                h2 = h.clone()
                for bi in range(4):
                    h2[bi, s_si[bi], :] = extracted_mid[bi]
                return _replace_hidden_in_output(output, h2)
            return output

        h1 = model.model.layers[mid_layer].register_forward_hook(_id_hook)
        try:
            id_out = model(input_ids=s_ids, attention_mask=s_mask, position_ids=s_pos, use_cache=False)
        finally:
            h1.remove()
        assert fired_id[0], f"Identity hook did not fire on {model_key}!"
        id_diff = float((base_out.logits[:, -1, :] - id_out.logits[:, -1, :]).abs().max().item())
        assert id_diff < 1e-2, f"Hook identity diff too large on {model_key}: {id_diff}"

        # 2) Non-identity permuted check (must actually alter logits!)
        perm_mid = extracted_mid[torch.tensor([1, 2, 3, 0], device="cuda")]
        fired_sw = [False]
        def _sw_hook(_mod, _inp, output):
            h = _extract_hidden_from_output(output)
            if (not fired_sw[0]) and h.shape[1] == plen:
                fired_sw[0] = True
                h2 = h.clone()
                for bi in range(4):
                    h2[bi, s_si[bi], :] = perm_mid[bi]
                return _replace_hidden_in_output(output, h2)
            return output

        h2 = model.model.layers[mid_layer].register_forward_hook(_sw_hook)
        try:
            sw_out = model(input_ids=s_ids, attention_mask=s_mask, position_ids=s_pos, use_cache=False)
        finally:
            h2.remove()
        assert fired_sw[0], f"Swap hook did not fire on {model_key}!"
        sw_diff = float((base_out.logits[:, -1, :] - sw_out.logits[:, -1, :]).abs().max().item())
        assert sw_diff > 0.1, f"Non-identity swap failed to shift logits on {model_key}: sw_diff={sw_diff}"

        # 3) Exact write-readback captured by forward_pre_hook on layers[mid_layer + 1] (Opus R2 N4: safe on transformers 5.x!)
        v_probe = torch.linspace(-1.0, 1.0, extracted_mid.shape[-1], device="cuda", dtype=extracted_mid.dtype)
        fired_pr = [False]
        captured_next: List[Any] = []

        def _pr_hook(_mod, _inp, output):
            h = _extract_hidden_from_output(output)
            if (not fired_pr[0]) and h.shape[1] == plen:
                fired_pr[0] = True
                h2 = h.clone()
                h2[0, s_si[0], :] = v_probe
                return _replace_hidden_in_output(output, h2)
            return output

        def _next_pre_hook(_mod, args):
            h_in = args[0]
            if h_in.shape[1] == plen:
                captured_next.append(h_in[0, s_si[0], :].detach().clone())

        h3 = model.model.layers[mid_layer].register_forward_hook(_pr_hook)
        h4 = model.model.layers[mid_layer + 1].register_forward_pre_hook(_next_pre_hook)
        try:
            _ = model(input_ids=s_ids, attention_mask=s_mask, position_ids=s_pos, use_cache=False)
        finally:
            h3.remove()
            h4.remove()
        assert fired_pr[0], f"Probe hook did not fire on {model_key}!"
        assert len(captured_next) == 1, f"Next-layer pre_hook did not capture input on {model_key}!"
        rb_diff = float((captured_next[0] - v_probe).abs().max().item())
        assert rb_diff < 1e-3, f"Readback mismatch layers[{mid_layer}] -> layers[{mid_layer+1}] on {model_key}: {rb_diff}"
        print(
            f"  [hook verify {model_key}] layer={mid_layer} id_diff={id_diff:.2e} "
            f"perm_logit_diff={sw_diff:.3f} next_layer_readback_diff={rb_diff:.2e} OK",
            flush=True,
        )


def run_batched_causal_swaps(
    model: Any,
    tokenizer: Any,
    seqs: Sequence[List[int]],
    subj_idxs: Sequence[int],
    layer_idx: int,
    base_item_ids: Sequence[int],
    target_answers: Sequence[str],
    orig_answers: Sequence[Optional[str]],
    mapped_vectors: np.ndarray,
    *,
    batch_size: int = 48,
    max_new_tokens: int = 6,
) -> np.ndarray:
    """Execute batched single-token activation swaps at `layer_idx` during prefill
    (guarded by h.shape[1] == plen) and return binary per-item success array (uint8)."""
    import torch

    N = len(base_item_ids)
    hits = np.zeros(N, dtype=np.uint8)
    if N == 0:
        return hits
    vec_tensor_all = torch.tensor(mapped_vectors, dtype=torch.bfloat16)

    with torch.no_grad():
        for s0 in range(0, N, batch_size):
            e0 = min(N, s0 + batch_size)
            b_ids_list = [seqs[i] for i in base_item_ids[s0:e0]]
            b_si_list = [subj_idxs[i] for i in base_item_ids[s0:e0]]
            inp, mask, _pos, shifted_si = left_pad_batch(b_ids_list, b_si_list, tokenizer.pad_token_id)
            inp, mask = inp.cuda(), mask.cuda()
            b_vecs = vec_tensor_all[s0:e0].cuda()
            B = e0 - s0
            plen = inp.shape[1]

            fired = [False]
            def _swap_hook(_mod, _inp, output):
                h = _extract_hidden_from_output(output)
                if (not fired[0]) and h.shape[1] == plen:
                    fired[0] = True
                    h2 = h.clone()
                    for bi in range(B):
                        h2[bi, shifted_si[bi], :] = b_vecs[bi]
                    return _replace_hidden_in_output(output, h2)
                return output

            handle = model.model.layers[layer_idx].register_forward_hook(_swap_hook)
            try:
                gen = _greedy_generate(
                    model, inp, mask,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                )
            finally:
                handle.remove()
            assert fired[0], f"Swap hook failed to fire on batch [{s0}:{e0}] at layer {layer_idx}!"

            dec = tokenizer.batch_decode(gen[:, plen:], skip_special_tokens=True)
            for bi, text in enumerate(dec):
                idx = s0 + bi
                ok_new = match_generation(text, target_answers[idx])
                orig_a = orig_answers[idx]
                ok_not_orig = True if orig_a is None else (not match_generation(text, orig_a))
                if ok_new and ok_not_orig:
                    hits[idx] = 1
    return hits


def _score_candidate_list_logprobs(
    model: Any,
    tokenizer: Any,
    prompt: str,
    candidates: Sequence[str],
) -> np.ndarray:
    """Exact teacher-forced length-normalized continuation log-prob for each candidate,
    using joint prompt+' '+cand tokenization (P1-2, N3 safe for rare boundary merges)."""
    import torch

    p_ids_list: List[int] = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    p_len = len(p_ids_list)
    scores = np.full(len(candidates), -1e9, dtype=np.float64)
    valid_pos: List[int] = []
    cand_seqs: List[List[int]] = []
    cand_lens: List[int] = []
    for idx, c in enumerate(candidates):
        try:
            c_toks = tokenize_candidate_suffix(tokenizer, prompt, p_ids_list, c)
        except AssertionError:
            # Rare subject-specific punctuation merge on a distractor: skip safely (N3)
            continue
        if not c_toks:
            continue
        valid_pos.append(idx)
        cand_seqs.append(p_ids_list + c_toks)
        cand_lens.append(len(c_toks))

    if not cand_seqs:
        return scores
    max_c = max(len(s) for s in cand_seqs)
    cb = len(cand_seqs)
    c_in = torch.full((cb, max_c), tokenizer.pad_token_id, dtype=torch.long, device="cuda")
    c_mk = torch.zeros((cb, max_c), dtype=torch.long, device="cuda")
    for bi, s in enumerate(cand_seqs):
        c_in[bi, :len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
        c_mk[bi, :len(s)] = 1
    c_pos = c_mk.long().cumsum(-1) - 1
    c_pos.masked_fill_(c_mk == 0, 0)

    logits = model(input_ids=c_in, attention_mask=c_mk, position_ids=c_pos, use_cache=False).logits.float()
    logp = torch.log_softmax(logits[:, :-1, :], dim=-1)
    for bi, clen in enumerate(cand_lens):
        tok_targets = c_in[bi, p_len:p_len + clen]
        tok_lp = logp[bi, p_len - 1:p_len - 1 + clen, :].gather(1, tok_targets[:, None]).squeeze(1)
        scores[valid_pos[bi]] = float(tok_lp.mean().item())
    return scores


def _maybe_cleanup_hf_cache(repo_id: str, min_free_gb: float = 45.0) -> None:
    """If free disk drops below min_free_gb, purge this model's HF snapshot cache (P2)."""
    try:
        st = shutil.disk_usage("/content" if Path("/content").exists() else "/")
        free_gb = st.free / (1024 ** 3)
        if free_gb >= min_free_gb:
            return
        hf_hub = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))) / "hub"
        slug = "models--" + repo_id.replace("/", "--")
        target = hf_hub / slug
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
            print(f"  [disk hygiene] freed HF cache {target} (free was {free_gb:.1f} GB)", flush=True)
    except Exception:
        pass


def extract_llm_cache(
    model_key: str,
    repo_id: str,
    dataset: Dict[str, Any],
    cache_dir: Path,
    provenance: Dict[str, Any],
    *,
    batch_size: int = 48,
    max_new_tokens: int = 6,
    cleanup_hf_cache: bool = False,
) -> Path:
    """Extract & atomically checkpoint float32 hidden states, recall, val+test
    subject-lifted dark-memory checks, and val self-swap canonical layer."""
    out_dir = cache_dir / f"llm_{model_key}"
    done_flag = out_dir / "DONE.json"
    if done_flag.exists():
        try:
            cached = json.loads(done_flag.read_text())
            if provenance_matches(cached, provenance):
                print(f"[cache hit, provenance verified] {model_key} at {out_dir}", flush=True)
                return out_dir
            print(f"[stale cache ignored] {model_key} provenance mismatch -> re-extracting", flush=True)
        except Exception:
            print(f"[corrupt cache ignored] {model_key} -> re-extracting", flush=True)

    import torch

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== EXTRACTING LLM {model_key} ({repo_id}) ===", flush=True)

    model, tokenizer = _load_causal_lm(repo_id)
    num_layers = int(model.config.num_hidden_layers)
    hidden_size = int(model.config.hidden_size)
    cand_layers = candidate_layers_for_depth(num_layers)
    print(f"  loaded {model_key}: L={num_layers}, d={hidden_size}, cand_layers={cand_layers}", flush=True)

    items = dataset["items"]
    N = len(items)

    # Pre-tokenize all primary prompts with template-exact subject localization (P2)
    seqs: List[List[int]] = []
    subj_idxs: List[int] = []
    for it in items:
        ids, si = locate_subject_last_token(tokenizer, it["primary_template"], it["subject"])
        seqs.append(ids)
        subj_idxs.append(si)

    # Strict 3-part hook verification (P1-11)
    mid_layer = cand_layers[len(cand_layers) // 2]
    verify_hook_mechanics(model, tokenizer, seqs, subj_idxs, mid_layer, model_key)

    # Pass 1: Extract FLOAT32 hidden states + next-token entropy + baseline greedy generation (P2)
    hidden_by_layer = {ell: np.zeros((N, hidden_size), dtype=np.float32) for ell in cand_layers}
    next_tok_entropy = np.zeros(N, dtype=np.float32)
    base_gens: List[str] = [""] * N
    base_correct = np.zeros(N, dtype=np.uint8)

    with torch.no_grad():
        for start in range(0, N, batch_size):
            end = min(N, start + batch_size)
            b_ids, b_mask, b_pos, b_si = left_pad_batch(seqs[start:end], subj_idxs[start:end], tokenizer.pad_token_id)
            b_ids, b_mask, b_pos = b_ids.cuda(), b_mask.cuda(), b_pos.cuda()
            B = end - start

            out = model(
                input_ids=b_ids, attention_mask=b_mask, position_ids=b_pos,
                output_hidden_states=True, use_cache=False,
            )
            logits_last = out.logits[:, -1, :].float()
            probs = torch.softmax(logits_last, dim=-1)
            ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
            next_tok_entropy[start:end] = ent.cpu().numpy()

            b_arange = torch.arange(B, device="cuda")
            si_t = torch.tensor(b_si, device="cuda")
            for ell in cand_layers:
                vec = out.hidden_states[ell + 1][b_arange, si_t, :].float().cpu().numpy()
                assert np.all(np.isfinite(vec)), f"Non-finite hidden state in {model_key} layer {ell}!"
                hidden_by_layer[ell][start:end] = vec
            del out, logits_last, probs

            gen_ids = _greedy_generate(
                model, b_ids, b_mask,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
            prompt_len = b_ids.shape[1]
            decoded = tokenizer.batch_decode(gen_ids[:, prompt_len:], skip_special_tokens=True)
            for bi, text in enumerate(decoded):
                gi = start + bi
                base_gens[gi] = text
                if match_generation(text, items[gi]["object"]):
                    base_correct[gi] = 1
            if (start // batch_size) % 25 == 0 or end == N:
                print(f"  [{model_key}] pass1 {end}/{N} | running acc={base_correct[:end].mean():.3f}", flush=True)

    # Pass 2: Dark-memory verification on BOTH val misses AND test misses (P1-2, P1-3)
    miss_ids = [it["id"] for it in items if it["split"] in ("val", "test") and base_correct[it["id"]] == 0]
    train_by_rel: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    seen_demo_ids: Dict[str, set] = collections.defaultdict(set)
    for it in items:
        if it["split"] == "train" and base_correct[it["id"]] == 1:
            train_by_rel[it["relation_id"]].append(it)
            seen_demo_ids[it["relation_id"]].add(it["id"])
    # Deduplicated fallback (P2)
    for it in items:
        rid = it["relation_id"]
        if it["split"] == "train" and len(train_by_rel[rid]) < 5 and it["id"] not in seen_demo_ids[rid]:
            train_by_rel[rid].append(it)
            seen_demo_ids[rid].add(it["id"])

    dm_icl = np.zeros(N, dtype=np.uint8)
    dm_para = np.zeros(N, dtype=np.uint8)
    dm_rank = np.zeros(N, dtype=np.uint8)
    dm_rank_pmi = np.full(N, np.nan, dtype=np.float32)

    if miss_ids:
        icl_prompts: List[str] = []
        para_prompts: List[str] = []
        for idx in miss_ids:
            it = items[idx]
            demos = [d for d in train_by_rel[it["relation_id"]] if not answers_collide(d["object"], it["object"])][:3]
            prefix = "\n".join(f"{d['primary_prompt']} {d['object']}." for d in demos)
            icl_prompts.append(f"{prefix}\n{it['primary_prompt']}" if prefix else it["primary_prompt"])
            para_prompts.append(it["paraphrase_prompt"])

        with torch.no_grad():
            for tag, prompt_list, target_arr in (("icl", icl_prompts, dm_icl), ("para", para_prompts, dm_para)):
                for s0 in range(0, len(miss_ids), batch_size):
                    e0 = min(len(miss_ids), s0 + batch_size)
                    enc = tokenizer(prompt_list[s0:e0], return_tensors="pt", padding=True, add_special_tokens=True)
                    gen = _greedy_generate(
                        model, enc["input_ids"].cuda(), enc["attention_mask"].cuda(),
                        max_new_tokens=max_new_tokens,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                    plen = enc["input_ids"].shape[1]
                    dec = tokenizer.batch_decode(gen[:, plen:], skip_special_tokens=True)
                    for bi, text in enumerate(dec):
                        gi = miss_ids[s0 + bi]
                        if match_generation(text, items[gi]["object"]):
                            target_arr[gi] = 1
                print(f"  [{model_key}] dark-mem {tag}: {int(target_arr[miss_ids].sum())}/{len(miss_ids)}", flush=True)

            # 2c: Subject-lifted candidate ranking (P1-2 + P1-3)
            # Precompute subject-ablated placeholder log-probs per (relation, candidate) ONCE!
            null_lp_cache: Dict[str, Dict[str, float]] = {}
            for rid, spec in RELATION_SPECS.items():
                null_prompt = spec["primary"].format(spec["placeholder"])
                all_cands_rel = sorted(
                    set(dataset["rel_vocab_train"][rid]) | {items[gi]["object"] for gi in miss_ids if items[gi]["relation_id"] == rid}
                )
                if not all_cands_rel:
                    null_lp_cache[rid] = {}
                    continue
                null_map: Dict[str, float] = {}
                for c0 in range(0, len(all_cands_rel), 64):
                    c_chunk = all_cands_rel[c0:c0 + 64]
                    sc = _score_candidate_list_logprobs(model, tokenizer, null_prompt, c_chunk)
                    for c_str, val in zip(c_chunk, sc):
                        null_map[c_str] = float(val)
                null_lp_cache[rid] = null_map

            rng_rank = np.random.default_rng(SEED + 17)
            for pos_i, gi in enumerate(miss_ids):
                it = items[gi]
                rid = it["relation_id"]
                true_obj = it["object"]
                vocab = [o for o in dataset["rel_vocab_train"][rid] if not answers_collide(o, true_obj)]
                if len(vocab) > 49:
                    pick = rng_rank.choice(len(vocab), size=49, replace=False)
                    distractors = [vocab[int(k)] for k in pick]
                else:
                    distractors = vocab
                cands = [true_obj] + distractors
                if len(cands) < 2:
                    continue
                lp_subj = _score_candidate_list_logprobs(model, tokenizer, it["primary_prompt"], cands)
                lp_null = np.array([null_lp_cache[rid][c] for c in cands], dtype=np.float64)
                delta_lp = lp_subj - lp_null
                dm_rank_pmi[gi] = float(delta_lp[0])
                # Require #1 by raw lp_subj AND #1 by subject-lifted PMI AND lift >= DM_PMI_MIN_NATS
                if int(np.argmax(lp_subj)) == 0 and int(np.argmax(delta_lp)) == 0 and float(delta_lp[0]) >= DM_PMI_MIN_NATS:
                    dm_rank[gi] = 1
                if (pos_i + 1) % 400 == 0 or (pos_i + 1) == len(miss_ids):
                    print(f"  [{model_key}] dark-mem rank (PMI-lifted) {pos_i+1}/{len(miss_ids)} hits={int(dm_rank[miss_ids].sum())}", flush=True)

    # Pass 3: Val self-swap across candidate layers -> canonical key layer ell_m* (P2 true O(M) hub!)
    val_recalled = [it["id"] for it in items if it["split"] == "val" and base_correct[it["id"]] == 1]
    val_self_pairs = build_swap_pairs(items, val_recalled, seed=SEED + 55)[:250]
    self_val_acc: Dict[str, float] = {}
    if val_self_pairs:
        vb = [p[0] for p in val_self_pairs]
        vs = [p[1] for p in val_self_pairs]
        vt = [items[j]["object"] for j in vs]
        vo = [items[i]["object"] for i in vb]
        for ell in cand_layers:
            h_s = run_batched_causal_swaps(
                model, tokenizer, seqs, subj_idxs, ell, vb, vt, vo,
                hidden_by_layer[ell][vs].astype(np.float64),
                batch_size=batch_size,
            )
            self_val_acc[str(ell)] = float(h_s.mean())
    else:
        for ell in cand_layers:
            self_val_acc[str(ell)] = 0.0

    best_deeper = max(cand_layers[1:], key=lambda l: self_val_acc[str(l)])
    # Match comment exactly (P2): exclude 0.06 unless it strictly beats all deeper layers!
    canon_layer = cand_layers[0] if self_val_acc[str(cand_layers[0])] > self_val_acc[str(best_deeper)] else best_deeper
    print(f"  [{model_key}] val self-swap={self_val_acc} -> canonical layer=L{canon_layer}", flush=True)

    # Save arrays atomically
    for ell, arr in hidden_by_layer.items():
        atomic_np_save(out_dir / f"H_layer_{ell}.npy", arr)
    atomic_np_save(out_dir / "base_correct.npy", base_correct)
    atomic_np_save(out_dir / "next_tok_entropy.npy", next_tok_entropy)
    atomic_np_save(out_dir / "dm_icl.npy", dm_icl)
    atomic_np_save(out_dir / "dm_para.npy", dm_para)
    atomic_np_save(out_dir / "dm_rank.npy", dm_rank)
    atomic_np_save(out_dir / "dm_rank_pmi.npy", dm_rank_pmi)

    test_miss_ids = [i for i in miss_ids if items[i]["split"] == "test"]
    val_miss_ids = [i for i in miss_ids if items[i]["split"] == "val"]
    dm_any = (dm_icl | dm_para | dm_rank) > 0
    meta = {
        "provenance": provenance,
        "model_key": model_key,
        "repo_id": repo_id,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "cand_layers": cand_layers,
        "canon_layer": int(canon_layer),
        "self_val_acc_own": self_val_acc,
        "n_items": N,
        "acc_all": float(base_correct.mean()),
        "acc_train": float(np.mean([base_correct[it["id"]] for it in items if it["split"] == "train"])),
        "acc_val": float(np.mean([base_correct[it["id"]] for it in items if it["split"] == "val"])),
        "acc_test": float(np.mean([base_correct[it["id"]] for it in items if it["split"] == "test"])),
        "n_val_misses": len(val_miss_ids),
        "n_test_misses": len(test_miss_ids),
        "dm_test_breakdown": {
            "icl": int(dm_icl[test_miss_ids].sum()) if test_miss_ids else 0,
            "para": int(dm_para[test_miss_ids].sum()) if test_miss_ids else 0,
            "rank": int(dm_rank[test_miss_ids].sum()) if test_miss_ids else 0,
            "any": int(dm_any[test_miss_ids].sum()) if test_miss_ids else 0,
        },
        "dm_val_breakdown": {
            "icl": int(dm_icl[val_miss_ids].sum()) if val_miss_ids else 0,
            "para": int(dm_para[val_miss_ids].sum()) if val_miss_ids else 0,
            "rank": int(dm_rank[val_miss_ids].sum()) if val_miss_ids else 0,
            "any": int(dm_any[val_miss_ids].sum()) if val_miss_ids else 0,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    atomic_write_json(out_dir / "base_gens.json", base_gens)
    atomic_write_json(done_flag, meta, indent=2)
    print(
        f"=== DONE {model_key} in {meta['elapsed_s']}s | acc_test={meta['acc_test']:.3f} | "
        f"canon=L{canon_layer} | dm_test={meta['dm_test_breakdown']} ===",
        flush=True,
    )

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    if cleanup_hf_cache:
        _maybe_cleanup_hf_cache(repo_id)
    return out_dir


def extract_embedder_cache(
    emb_key: str,
    repo_id: str,
    dataset: Dict[str, Any],
    cache_dir: Path,
    provenance: Dict[str, Any],
    *,
    batch_size: int = 128,
) -> Path:
    """Extract float32 subject-only & contextualized embeddings with provenance check."""
    out_dir = cache_dir / f"emb_{emb_key}"
    done_flag = out_dir / "DONE.json"
    if done_flag.exists():
        try:
            cached = json.loads(done_flag.read_text())
            if provenance_matches(cached, provenance):
                print(f"[cache hit, provenance verified] embedder {emb_key} at {out_dir}", flush=True)
                return out_dir
            print(f"[stale cache ignored] embedder {emb_key} -> re-extracting", flush=True)
        except Exception:
            pass

    import torch
    from transformers import AutoModel, AutoTokenizer

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== EXTRACTING EMBEDDER {emb_key} ({repo_id}) ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(repo_id, use_fast=True)
    model = AutoModel.from_pretrained(repo_id, dtype=torch.bfloat16).cuda()
    model.eval()
    items = dataset["items"]

    def _encode_texts(texts: List[str]) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for s0 in range(0, len(texts), batch_size):
                e0 = min(len(texts), s0 + batch_size)
                enc = tokenizer(texts[s0:e0], padding=True, truncation=True, max_length=128, return_tensors="pt")
                enc = {k: v.cuda() for k, v in enc.items()}
                res = model(**enc)
                if "bge" in emb_key:
                    vec = res.last_hidden_state[:, 0, :].float()
                else:
                    mask = enc["attention_mask"].unsqueeze(-1).float()
                    vec = (res.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)
                vec = torch.nn.functional.normalize(vec, p=2, dim=-1)
                arr = vec.cpu().numpy().astype(np.float32)
                assert np.all(np.isfinite(arr))
                outs.append(arr)
        return np.vstack(outs)

    prefix = "passage: " if "e5" in emb_key else ""
    E_subj = _encode_texts([prefix + it["subject"] for it in items])
    E_ctx = _encode_texts([prefix + it["primary_prompt"] for it in items])

    atomic_np_save(out_dir / "E_subject.npy", E_subj)
    atomic_np_save(out_dir / "E_context.npy", E_ctx)
    meta = {
        "provenance": provenance,
        "emb_key": emb_key,
        "repo_id": repo_id,
        "dim": int(E_subj.shape[1]),
        "n_items": len(items),
        "elapsed_s": round(time.time() - t0, 1),
    }
    atomic_write_json(done_flag, meta, indent=2)
    print(f"=== DONE embedder {emb_key} dim={meta['dim']} in {meta['elapsed_s']}s ===", flush=True)

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return out_dir


# --------------------------------------------------------------------------- #
# Cache Loaders & Pre-Eval Power Gate (Opus Power Audit)
# --------------------------------------------------------------------------- #

def load_llm_cache(cache_dir: Path, model_key: str, provenance: Dict[str, Any]) -> Dict[str, Any]:
    d = cache_dir / f"llm_{model_key}"
    meta = json.loads((d / "DONE.json").read_text())
    assert provenance_matches(meta, provenance), f"Provenance mismatch for cached LLM {model_key}!"
    H = {int(ell): np.load(d / f"H_layer_{ell}.npy") for ell in meta["cand_layers"]}
    return {
        "meta": meta,
        "H": H,
        "base_correct": np.load(d / "base_correct.npy"),
        "entropy": np.load(d / "next_tok_entropy.npy"),
        "dm_icl": np.load(d / "dm_icl.npy"),
        "dm_para": np.load(d / "dm_para.npy"),
        "dm_rank": np.load(d / "dm_rank.npy"),
        "dm_rank_pmi": np.load(d / "dm_rank_pmi.npy"),
    }


def load_emb_cache(cache_dir: Path, emb_key: str, provenance: Dict[str, Any]) -> Dict[str, Any]:
    d = cache_dir / f"emb_{emb_key}"
    meta = json.loads((d / "DONE.json").read_text())
    assert provenance_matches(meta, provenance), f"Provenance mismatch for cached embedder {emb_key}!"
    return {
        "meta": meta,
        "E_subject": np.load(d / "E_subject.npy"),
        "E_context": np.load(d / "E_context.npy"),
    }


def run_power_gate(
    dataset: Dict[str, Any],
    cache_dir: Path,
    provenance: Dict[str, Any],
) -> Dict[str, Any]:
    """Pre-eval power gate inspecting ONLY recall & dark-memory pools (zero test swap touch)."""
    items = dataset["items"]
    N = len(items)
    core_names = list(CORE_LLMS.keys())
    llm_data = {k: load_llm_cache(cache_dir, k, provenance) for k in ALL_LLMS.keys()}

    core_all = np.ones(N, dtype=bool)
    for m in core_names:
        core_all &= (llm_data[m]["base_correct"] == 1)

    train_shared = [it["id"] for it in items if it["split"] == "train" and core_all[it["id"]]]
    val_shared = [it["id"] for it in items if it["split"] == "val" and core_all[it["id"]]]
    test_shared = [it["id"] for it in items if it["split"] == "test" and core_all[it["id"]]]
    test_pairs = build_swap_pairs(items, test_shared, seed=SEED + 2)

    dom_test_counts = {
        dom: sum(1 for i in test_shared if items[i]["domain"] == dom)
        for dom in DOMAINS
    }
    etype_test_counts = {
        et: sum(1 for i in test_shared if items[i]["entity_type"] == et)
        for et in ENTITY_TYPES
    }

    per_recip_dm: Dict[str, Dict[str, int]] = {}
    pooled_dm_3of4 = 0
    pooled_dm_4of4 = 0
    for recip in core_names:
        donors = [d for d in core_names if d != recip]
        donor_sum = sum(llm_data[d]["base_correct"].astype(np.int32) for d in donors)
        recip_miss = (llm_data[recip]["base_correct"] == 0)
        dm_any = (llm_data[recip]["dm_icl"] | llm_data[recip]["dm_para"] | llm_data[recip]["dm_rank"]) > 0
        m3 = [it["id"] for it in items if it["split"] == "test" and recip_miss[it["id"]] and donor_sum[it["id"]] >= DM_MIN_DONORS]
        m4 = [it["id"] for it in items if it["split"] == "test" and recip_miss[it["id"]] and donor_sum[it["id"]] == len(donors)]
        dm3 = [i for i in m3 if dm_any[i]]
        dm4 = [i for i in m4 if dm_any[i]]
        pooled_dm_3of4 += len(dm3)
        pooled_dm_4of4 += len(dm4)
        per_recip_dm[recip] = {"misses_3of4": len(m3), "dm_3of4": len(dm3), "misses_4of4": len(m4), "dm_4of4": len(dm4)}

    h2_status = "confirmatory" if pooled_dm_3of4 >= GATE_MIN_POOLED_DM else "underpowered_exploratory"
    e5b_status = "ready" if len(train_shared) >= (ICP_N_PAIRED + 256) else "skipped_underpowered"

    gate = {
        "provenance": provenance,
        "train_shared": len(train_shared),
        "val_shared": len(val_shared),
        "test_shared": len(test_shared),
        "test_deranged_pairs": len(test_pairs),
        "domain_test_shared": dom_test_counts,
        "entity_type_test_shared": etype_test_counts,
        "per_recipient_dm": per_recip_dm,
        "pooled_dm_3of4": pooled_dm_3of4,
        "pooled_dm_4of4": pooled_dm_4of4,
        "train_gate_ok": len(train_shared) >= GATE_MIN_TRAIN_SHARED,
        "test_gate_ok": len(test_shared) >= GATE_MIN_TEST_SHARED,
        "H2_power_status": h2_status,
        "E5b_power_status": e5b_status,
        "per_model_recall_test": {k: llm_data[k]["meta"]["acc_test"] for k in ALL_LLMS.keys()},
        "canonical_layers": {k: llm_data[k]["meta"]["canon_layer"] for k in ALL_LLMS.keys()},
    }
    atomic_write_json(cache_dir / "power_gate.json", gate, indent=2)
    print("\n=== PRE-EVAL POWER GATE ===", flush=True)
    print(json.dumps({k: v for k, v in gate.items() if k != "provenance"}, indent=2), flush=True)
    return gate


# --------------------------------------------------------------------------- #
# Full Evaluation Pipeline (E1-E5 + 9-Test Holm-Bonferroni + decide())
# --------------------------------------------------------------------------- #

def _load_block_ck(block_dir: Path, name: str, provenance: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    p = block_dir / f"{name}.json"
    if not p.exists():
        return None
    try:
        obj = json.loads(p.read_text())
        if provenance_matches(obj, provenance):
            return obj["data"]
    except Exception:
        return None
    return None


def _save_block_ck(block_dir: Path, name: str, data: Dict[str, Any], provenance: Dict[str, Any]) -> None:
    atomic_write_json(block_dir / f"{name}.json", {"provenance": provenance, "data": data})


def run_eval_all(
    dataset: Dict[str, Any],
    cache_dir: Path,
    out_path: Path,
    extract_provenance: Dict[str, Any],
    eval_provenance: Dict[str, Any],
    gate_info: Dict[str, Any],
    *,
    batch_size: int = 48,
    cleanup_hf_cache: bool = False,
) -> Dict[str, Any]:
    """Run all E1-E5 causal evaluations with per-block provenance-checked checkpoints,
    true O(M) canonical-layer hub, cluster-bootstrapped statistics, and decide()."""
    import torch

    t_start = time.time()
    items = dataset["items"]
    N = len(items)
    core_names = list(CORE_LLMS.keys())

    llm_data = {k: load_llm_cache(cache_dir, k, extract_provenance) for k in ALL_LLMS.keys()}
    emb_data = {k: load_emb_cache(cache_dir, k, extract_provenance) for k in EMBEDDERS.keys()}
    provenance = eval_provenance

    core_all_recalled = np.ones(N, dtype=bool)
    for m in core_names:
        core_all_recalled &= (llm_data[m]["base_correct"] == 1)

    train_shared = [it["id"] for it in items if it["split"] == "train" and core_all_recalled[it["id"]]]
    val_shared = [it["id"] for it in items if it["split"] == "val" and core_all_recalled[it["id"]]]
    test_shared = [it["id"] for it in items if it["split"] == "test" and core_all_recalled[it["id"]]]
    print(f"[shared 5-model recalled pool] train={len(train_shared)}, val={len(val_shared)}, test={len(test_shared)}", flush=True)

    val_pairs_shared = build_swap_pairs(items, val_shared, seed=SEED + 1)
    test_pairs_shared = build_swap_pairs(items, test_shared, seed=SEED + 2)
    print(f"[shared deranged swap pairs] val={len(val_pairs_shared)}, test={len(test_pairs_shared)}", flush=True)

    # Canonical layers (selected on val during extract!)
    canon_layer = {m: int(llm_data[m]["meta"]["canon_layer"]) for m in ALL_LLMS.keys()}
    print(f"[canonical layers] {canon_layer}", flush=True)

    # Fit ONE SINGLE O(M) 5-model canonical hub on train_shared (P2: true O(M) hub for H3!)
    # Select its D_hub_all5 strictly on val_shared retrieval proxy (zero test touch!)
    all5_canon_tr = {m: llm_data[m]["H"][canon_layer[m]][train_shared].astype(np.float64) for m in core_names}
    all5_canon_va = {m: llm_data[m]["H"][canon_layer[m]][val_shared].astype(np.float64) for m in core_names}
    best_hub5_ret = (-1.0, None)
    for d_cand in D_E1_GRID:
        hub_try = fit_gpa_hub(all5_canon_tr, D_hub=d_cand)
        rets = []
        for a in core_names:
            for b in core_names:
                if a == b:
                    continue
                pred_b = hub_try.decode_to(b, hub_try.encode_single(a, all5_canon_va[a]))
                rets.append(paired_retrieval_top1(pred_b, all5_canon_va[b]))
        mean_r = float(np.mean(rets))
        if mean_r > best_hub5_ret[0]:
            best_hub5_ret = (mean_r, d_cand)
    D_hub_all5 = best_hub5_ret[1]
    hub_all5 = fit_gpa_hub(all5_canon_tr, D_hub=D_hub_all5)
    print(
        f"[TRUE O(M) shared 5-model hub] D_hub_all5={hub_all5.D_hub} (val_grid={D_hub_all5}, "
        f"val_mean_ret={best_hub5_ret[0]:.3f}, gpa_last_res={hub_all5.gpa_residuals[-1]:.2e})",
        flush=True,
    )

    # Pre-fit canonical pairwise maps T_{A->B} for E4b chained swaps A -> B -> C
    canon_pair_maps: Dict[Tuple[str, str], LinearRotationMap] = {}
    for a in core_names:
        for b in core_names:
            if a != b:
                canon_pair_maps[(a, b)] = fit_procrustes_map(all5_canon_tr[a], all5_canon_tr[b], D=None)

    recip_results: Dict[str, Any] = {}
    tb = [p[0] for p in test_pairs_shared]
    ts = [p[1] for p in test_pairs_shared]
    tt = [items[j]["object"] for j in ts]
    to = [items[i]["object"] for i in tb]
    n_test = len(tb)

    # Build strict wrong-subject control indices (P2 + N7: obj not colliding with o_i OR o_j; mask unmatched as NaN!)
    rng_ctrl = np.random.default_rng(SEED + 99)
    wrong_ts = list(ts)
    wrong_valid_mask = [False] * n_test
    by_rel_pos: Dict[str, List[int]] = collections.defaultdict(list)
    for pos, j in enumerate(ts):
        by_rel_pos[items[j]["relation_id"]].append(pos)
    for rid, poses in by_rel_pos.items():
        rel_items = [ts[p] for p in poses]
        for p in poses:
            oi = items[tb[p]]["object"]
            oj = items[ts[p]]["object"]
            cands = [cand_j for cand_j in rel_items if cand_j != ts[p] and (not answers_collide(items[cand_j]["object"], oi)) and (not answers_collide(items[cand_j]["object"], oj))]
            if cands:
                wrong_ts[p] = int(cands[int(rng_ctrl.integers(0, len(cands)))])
                wrong_valid_mask[p] = True

    val_base_ids = [p[0] for p in val_pairs_shared]
    val_src_ids = [p[1] for p in val_pairs_shared]
    val_tgt_ans = [items[j]["object"] for j in val_src_ids]
    val_orig_ans = [items[i]["object"] for i in val_base_ids]
    v_cap = min(250, len(val_pairs_shared))
    vb, vs, vt, vo = val_base_ids[:v_cap], val_src_ids[:v_cap], val_tgt_ans[:v_cap], val_orig_ans[:v_cap]

    rng_anc = np.random.default_rng(SEED + 600)
    anc_perm = rng_anc.permutation(len(train_shared))

    for recip in core_names:
        ck_path = cache_dir / f"eval_recip_{recip}.json"
        if ck_path.exists():
            try:
                cached = json.loads(ck_path.read_text())
                if provenance_matches(cached, provenance):
                    print(f"[cache hit, provenance verified] recipient eval {recip}", flush=True)
                    recip_results[recip] = cached["data"]
                    continue
            except Exception:
                pass

        t_r = time.time()
        block_dir = cache_dir / f"eval_blocks_{recip}"
        block_dir.mkdir(parents=True, exist_ok=True)
        repo_id = CORE_LLMS[recip]
        print(f"\n================ EVALUATING RECIPIENT: {recip} ({repo_id}) ================", flush=True)

        model, tokenizer = _load_causal_lm(repo_id)
        seqs: List[List[int]] = []
        subj_idxs: List[int] = []
        for it in items:
            ids, si = locate_subject_last_token(tokenizer, it["primary_template"], it["subject"])
            seqs.append(ids)
            subj_idxs.append(si)

        cand_B = llm_data[recip]["meta"]["cand_layers"]
        donors = [d for d in core_names if d != recip]
        ell_B_canon = canon_layer[recip]

        # ------------------------------------------------------------------ #
        # Block 0: VAL-ONLY selection (zero test touch!)
        # ------------------------------------------------------------------ #
        sel = _load_block_ck(block_dir, "B0_val_sel", provenance)
        if sel is None:
            self_val_acc: Dict[int, float] = {}
            for ell_B in cand_B:
                Z_B_src = llm_data[recip]["H"][ell_B][vs].astype(np.float64)
                h_self = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B, vb, vt, vo, Z_B_src, batch_size=batch_size)
                self_val_acc[ell_B] = float(h_self.mean())
            best_deep_B = max(cand_B[1:], key=lambda l: self_val_acc[l])
            pool_B = list(cand_B) if self_val_acc[cand_B[0]] > self_val_acc[best_deep_B] else list(cand_B[1:])
            top_B_layers = sorted(pool_B, key=lambda l: self_val_acc[l], reverse=True)[:3]
            if ell_B_canon not in top_B_layers:
                top_B_layers = [ell_B_canon] + top_B_layers[:2]

            best_pair_layer: Dict[str, Dict[str, Any]] = {}
            mknn_pair_layer: Dict[str, Dict[str, Any]] = {}
            v_sub = val_shared[:min(200, len(val_shared))]
            for d in donors:
                cand_A = llm_data[d]["meta"]["cand_layers"]
                best_mk = (-1.0, cand_A[0], cand_B[0])
                for la in cand_A:
                    Za_v = llm_data[d]["H"][la][v_sub].astype(np.float64)
                    for lb in cand_B:
                        Zb_v = llm_data[recip]["H"][lb][v_sub].astype(np.float64)
                        mk = mknn_at_k(Za_v, Zb_v, k=10)
                        if mk > best_mk[0]:
                            best_mk = (mk, la, lb)
                mknn_pair_layer[d] = {"ell_A": int(best_mk[1]), "ell_B": int(best_mk[2]), "mknn": float(best_mk[0])}

                # Top-3 donor layers by val retrieval to ell_B_canon, then 3x3 exact causal val grid
                Zb_tr0 = llm_data[recip]["H"][ell_B_canon][train_shared].astype(np.float64)
                Zb_va0 = llm_data[recip]["H"][ell_B_canon][v_sub].astype(np.float64)
                ret_scores = []
                for la in cand_A[1:]:
                    mp = fit_procrustes_map(
                        llm_data[d]["H"][la][train_shared].astype(np.float64), Zb_tr0, D=None
                    )
                    ret_scores.append((paired_retrieval_top1(mp.transform(llm_data[d]["H"][la][v_sub].astype(np.float64)), Zb_va0), la))
                top_A_layers = [la for _, la in sorted(ret_scores, reverse=True)[:3]]
                if canon_layer[d] not in top_A_layers:
                    top_A_layers = [canon_layer[d]] + top_A_layers[:2]

                best_c = (-1.0, top_A_layers[0], top_B_layers[0])
                for la in top_A_layers:
                    Za_tr = llm_data[d]["H"][la][train_shared].astype(np.float64)
                    Za_vs = llm_data[d]["H"][la][vs].astype(np.float64)
                    for lb in top_B_layers:
                        Zb_tr = llm_data[recip]["H"][lb][train_shared].astype(np.float64)
                        mp = fit_procrustes_map(Za_tr, Zb_tr, D=None)
                        h_v = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, lb, vb, vt, vo, mp.transform(Za_vs), batch_size=batch_size)
                        av = float(h_v.mean())
                        if av > best_c[0]:
                            best_c = (av, la, lb)
                best_pair_layer[d] = {"ell_A": int(best_c[1]), "ell_B": int(best_c[2]), "val_acc": float(best_c[0])}
                print(f"  [{d} -> {recip}] val-opt=(L{best_c[1]}->L{best_c[2]}, {best_c[0]:.3f}) | canon=(L{canon_layer[d]}->L{ell_B_canon}) | mKNN=(L{best_mk[1]}->L{best_mk[2]})", flush=True)

            # Equal val D-selection budget for BOTH single donors (D_single*) and hub (D_hub*) at ell_B_canon (P1-4!)
            Zb_tr_c = llm_data[recip]["H"][ell_B_canon][train_shared].astype(np.float64)
            donor_tr_canon = {d: llm_data[d]["H"][canon_layer[d]][train_shared].astype(np.float64) for d in donors}
            donor_vs_canon = {d: llm_data[d]["H"][canon_layer[d]][vs].astype(np.float64) for d in donors}

            val_d_single: Dict[str, float] = {}
            for d_cand in D_E1_GRID:
                accs = []
                for d in donors:
                    mp = fit_procrustes_map(donor_tr_canon[d], Zb_tr_c, D=d_cand)
                    hv = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, vb, vt, vo, mp.transform(donor_vs_canon[d]), batch_size=batch_size)
                    accs.append(float(hv.mean()))
                val_d_single[str(d_cand)] = float(np.mean(accs))
            best_d_single_key = max(val_d_single.keys(), key=lambda k: val_d_single[k])
            D_single_star = None if best_d_single_key == "None" else int(best_d_single_key)

            val_d_hub: Dict[str, float] = {}
            for d_cand in D_E1_GRID:
                hub_t, mp_c_t, _, _ = fit_crossfit_centroid_maps(donor_tr_canon, Zb_tr_c, D_hub=d_cand)
                c_vs = hub_t.centroid(donor_vs_canon)
                hv = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, vb, vt, vo, mp_c_t.transform(c_vs), batch_size=batch_size)
                val_d_hub[str(d_cand)] = float(hv.mean())
            best_d_hub_key = max(val_d_hub.keys(), key=lambda k: val_d_hub[k])
            D_hub_star = None if best_d_hub_key == "None" else int(best_d_hub_key)

            # Embedder val selection strictly over ALL 3 embedders (H6 confirmatory picks from CONFIRMATORY_EMBEDDERS only!)
            emb_val_sel: Dict[str, Dict[str, Any]] = {}
            for ek in EMBEDDERS.keys():
                for emode in ("E_subject", "E_context"):
                    best_e = (-1.0, top_B_layers[0])
                    Ea_tr = emb_data[ek][emode][train_shared].astype(np.float64)
                    Ea_vs = emb_data[ek][emode][vs].astype(np.float64)
                    for lb in top_B_layers:
                        Zb_tr = llm_data[recip]["H"][lb][train_shared].astype(np.float64)
                        mp = fit_procrustes_map(Ea_tr, Zb_tr, D=None)
                        hv = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, lb, vb, vt, vo, mp.transform(Ea_vs), batch_size=batch_size)
                        av = float(hv.mean())
                        if av > best_e[0]:
                            best_e = (av, lb)
                    emb_val_sel[f"{ek}__{emode}"] = {"val_acc": float(best_e[0]), "ell_B": int(best_e[1])}

            top_donor = max(donors, key=lambda d: best_pair_layer[d]["val_acc"])
            sel = {
                "ell_B_canon": int(ell_B_canon),
                "self_val_acc": {str(k): v for k, v in self_val_acc.items()},
                "top_B_layers": [int(x) for x in top_B_layers],
                "best_pair_layer": best_pair_layer,
                "mknn_pair_layer": mknn_pair_layer,
                "top_donor": top_donor,
                "val_d_single": val_d_single,
                "D_single_star": D_single_star,
                "val_d_hub": val_d_hub,
                "D_hub_star": D_hub_star,
                "emb_val_sel": emb_val_sel,
            }
            _save_block_ck(block_dir, "B0_val_sel", sel, provenance)
            print(f"  [{recip}] B0 val sel: D_single*={D_single_star} ({val_d_single[best_d_single_key]:.3f}) | D_hub*={D_hub_star} ({val_d_hub[best_d_hub_key]:.3f})", flush=True)

        D_single_star = sel["D_single_star"]
        D_hub_star = sel["D_hub_star"]
        best_pair_layer = sel["best_pair_layer"]
        mknn_pair_layer = sel["mknn_pair_layer"]
        emb_val_sel = sel["emb_val_sel"]
        top_donor = sel["top_donor"]

        Zb_tr_c = llm_data[recip]["H"][ell_B_canon][train_shared].astype(np.float64)
        donor_tr_canon = {d: llm_data[d]["H"][canon_layer[d]][train_shared].astype(np.float64) for d in donors}
        donor_ts_canon = {d: llm_data[d]["H"][canon_layer[d]][ts].astype(np.float64) for d in donors}

        # ------------------------------------------------------------------ #
        # Block 1: E1 (Centroid vs Single Donors vs B-space Ensemble vs O(M) Hub) + E1-DM + E4a
        # ------------------------------------------------------------------ #
        e1_block = _load_block_ck(block_dir, "B1_E1_E4a", provenance)
        if e1_block is None:
            hits_self = run_batched_causal_swaps(
                model, tokenizer, seqs, subj_idxs, ell_B_canon, tb, tt, to,
                llm_data[recip]["H"][ell_B_canon][ts].astype(np.float64), batch_size=batch_size,
            )
            # Content-free mean-key null (P2)
            mu_B_vec = np.tile(Zb_tr_c.mean(axis=0, keepdims=True), (n_test, 1))
            hits_mean_key = run_batched_causal_swaps(
                model, tokenizer, seqs, subj_idxs, ell_B_canon, tb, tt, to, mu_B_vec, batch_size=batch_size,
            )

            hits_donors_matched: Dict[str, List[int]] = {}
            hits_donors_maxrank: Dict[str, List[int]] = {}
            hits_donors_opt: Dict[str, List[int]] = {}
            hits_donors_mknn: Dict[str, List[int]] = {}
            hits_donors_shuffled: Dict[str, List[int]] = {}
            hits_donors_rand_rot: Dict[str, List[int]] = {}
            hits_donors_same_rel_wrong: Dict[str, List[int]] = {}
            mapped_single_B: Dict[str, np.ndarray] = {}
            single_maps_matched: Dict[str, LinearRotationMap] = {}

            for d in donors:
                Za_tr = donor_tr_canon[d]
                Za_ts = donor_ts_canon[d]
                Za_wrong = llm_data[d]["H"][canon_layer[d]][wrong_ts].astype(np.float64)

                # Val-matched D_single_star at canonical layers (primary H1 comparator!)
                mp_m = fit_procrustes_map(Za_tr, Zb_tr_c, D=D_single_star)
                single_maps_matched[d] = mp_m
                pred_m = mp_m.transform(Za_ts)
                mapped_single_B[d] = pred_m
                hits_donors_matched[d] = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb, tt, to, pred_m, batch_size=batch_size).tolist()

                # Maximal-rank single donor at canonical layers (for H3 direct comparison!)
                if D_single_star is None:
                    hits_donors_maxrank[d] = hits_donors_matched[d]
                else:
                    mp_mr = fit_procrustes_map(Za_tr, Zb_tr_c, D=None)
                    hits_donors_maxrank[d] = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb, tt, to, mp_mr.transform(Za_ts), batch_size=batch_size).tolist()

                # Per-donor val-optimal (ell_A, ell_B) sensitivity arm (P0-4 Row 6!)
                la_o = best_pair_layer[d]["ell_A"]
                lb_o = best_pair_layer[d]["ell_B"]
                mp_o = fit_procrustes_map(
                    llm_data[d]["H"][la_o][train_shared].astype(np.float64),
                    llm_data[recip]["H"][lb_o][train_shared].astype(np.float64),
                    D=D_single_star,
                )
                hits_donors_opt[d] = run_batched_causal_swaps(
                    model, tokenizer, seqs, subj_idxs, lb_o, tb, tt, to,
                    mp_o.transform(llm_data[d]["H"][la_o][ts].astype(np.float64)), batch_size=batch_size,
                ).tolist()

                # mKNN-peak control
                la_mk = mknn_pair_layer[d]["ell_A"]
                lb_mk = mknn_pair_layer[d]["ell_B"]
                mp_mk = fit_procrustes_map(
                    llm_data[d]["H"][la_mk][train_shared].astype(np.float64),
                    llm_data[recip]["H"][lb_mk][train_shared].astype(np.float64),
                    D=None,
                )
                hits_donors_mknn[d] = run_batched_causal_swaps(
                    model, tokenizer, seqs, subj_idxs, lb_mk, tb, tt, to,
                    mp_mk.transform(llm_data[d]["H"][la_mk][ts].astype(np.float64)), batch_size=batch_size,
                ).tolist()

                # Shuffled-anchor null
                mp_sh = fit_procrustes_map(Za_tr, Zb_tr_c, D=D_single_star, shuffle_seed=SEED + 100 + donors.index(d))
                hits_donors_shuffled[d] = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb, tt, to, mp_sh.transform(Za_ts), batch_size=batch_size).tolist()

                # Rank/span-matched random orthogonal null
                mp_rr = fit_procrustes_map(Za_tr, Zb_tr_c, D=D_single_star, random_orthogonal_seed=SEED + 200 + donors.index(d))
                hits_donors_rand_rot[d] = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb, tt, to, mp_rr.transform(Za_ts), batch_size=batch_size).tolist()

                # Same-relation wrong-subject key null (non-colliding with o_i and o_j; unmatched masked as None/NaN, N7)
                h_wr = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb, tt, to, mp_m.transform(Za_wrong), batch_size=batch_size)
                hits_donors_same_rel_wrong[d] = [int(h_wr[p]) if wrong_valid_mask[p] else None for p in range(n_test)]

            # P1-5: B-space ensemble control: mean_d T_{d -> B}(z_d)
            z_bspace_ens = np.mean([mapped_single_B[d] for d in donors], axis=0)
            hits_bspace_ens = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb, tt, to, z_bspace_ens, batch_size=batch_size)

            # Cross-fitted leave-recipient-out Platonic Centroid C* -> B (uniform & val-weighted) (P1-4!)
            val_w = {d: max(best_pair_layer[d]["val_acc"], 0.01) for d in donors}
            hub_unif, mp_c_unif, mp_B_to_hub, _ = fit_crossfit_centroid_maps(donor_tr_canon, Zb_tr_c, D_hub=D_hub_star, weights=None)
            hub_wtd, mp_c_wtd, _, _ = fit_crossfit_centroid_maps(donor_tr_canon, Zb_tr_c, D_hub=D_hub_star, weights=val_w)
            _, mp_c_shuf, _, _ = fit_crossfit_centroid_maps(donor_tr_canon, Zb_tr_c, D_hub=D_hub_star, weights=None, shuffle_seed=SEED + 333)

            c_ts_unif = hub_unif.centroid(donor_ts_canon)
            c_ts_wtd = hub_wtd.centroid(donor_ts_canon)
            hits_centroid_unif = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb, tt, to, mp_c_unif.transform(c_ts_unif), batch_size=batch_size)
            hits_centroid_wtd = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb, tt, to, mp_c_wtd.transform(c_ts_wtd), batch_size=batch_size)
            hits_centroid_shuf = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb, tt, to, mp_c_shuf.transform(c_ts_unif), batch_size=batch_size)

            # True O(M) Shared 5-Model Hub Chaining A -> hub_all5 -> B (H3: ONE shared hub across all 5 models!)
            hits_hub_chain: Dict[str, List[int]] = {}
            for d in donors:
                z_via_hub = hub_all5.decode_to(recip, hub_all5.encode_single(d, donor_ts_canon[d]))
                hits_hub_chain[d] = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb, tt, to, z_via_hub, batch_size=batch_size).tolist()

            print(
                f"  [E1 {recip}] self={hits_self.mean():.3f} | C*_unif={hits_centroid_unif.mean():.3f} "
                f"| B_ens={hits_bspace_ens.mean():.3f} | mean_donor={np.mean([np.mean(v) for v in hits_donors_matched.values()]):.3f} "
                f"| shuf={hits_centroid_shuf.mean():.3f} | mean_key={hits_mean_key.mean():.3f}",
                flush=True,
            )

            # E1-DM & E4a: Dark Memories (>= 3 of 4 core donors recall! P0-4 Row 7)
            donor_recall_count = sum(llm_data[d]["base_correct"].astype(np.int32) for d in donors)
            recip_miss = (llm_data[recip]["base_correct"] == 0)
            dm_any_mask = (llm_data[recip]["dm_icl"] | llm_data[recip]["dm_para"] | llm_data[recip]["dm_rank"]) > 0

            val_miss_3 = [it["id"] for it in items if it["split"] == "val" and recip_miss[it["id"]] and donor_recall_count[it["id"]] >= DM_MIN_DONORS]
            test_miss_3 = [it["id"] for it in items if it["split"] == "test" and recip_miss[it["id"]] and donor_recall_count[it["id"]] >= DM_MIN_DONORS]
            test_dm_3 = [i for i in test_miss_3 if dm_any_mask[i]]

            def _item_subset_centroid(item_ids: Sequence[int]) -> np.ndarray:
                """Compute leave-recipient-out hub centroid using ONLY donors that recall each item i."""
                out_c = np.zeros((len(item_ids), hub_unif.D_hub), dtype=np.float64)
                # Pre-encode all 4 donors on item_ids
                enc_d = {d: hub_unif.encode_single(d, llm_data[d]["H"][canon_layer[d]][item_ids].astype(np.float64)) for d in donors}
                for pos, gi in enumerate(item_ids):
                    ok_ds = [d for d in donors if llm_data[d]["base_correct"][gi] == 1]
                    out_c[pos] = np.mean([enc_d[d][pos] for d in ok_ds], axis=0)
                return out_c

            dm_res: Dict[str, Any] = {
                "n_shared_misses_3of4": len(test_miss_3),
                "n_shared_dm_3of4": len(test_dm_3),
                "shared_dm_ids": test_dm_3,
                "n_donors_recalled": [int(donor_recall_count[i]) for i in test_dm_3],
                "check_flags": {
                    "icl": [int(llm_data[recip]["dm_icl"][i]) for i in test_dm_3],
                    "para": [int(llm_data[recip]["dm_para"][i]) for i in test_dm_3],
                    "rank": [int(llm_data[recip]["dm_rank"][i]) for i in test_dm_3],
                },
            }
            if test_dm_3:
                dm_ans = [items[i]["object"] for i in test_dm_3]
                dm_none = [None] * len(test_dm_3)
                dm_donor_hits: Dict[str, List[float]] = {}
                dm_donor_mapped_B: Dict[str, np.ndarray] = {}
                for d in donors:
                    Z_dm = llm_data[d]["H"][canon_layer[d]][test_dm_3].astype(np.float64)
                    pred_dm_B = single_maps_matched[d].transform(Z_dm)
                    dm_donor_mapped_B[d] = pred_dm_B
                    hd = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, test_dm_3, dm_ans, dm_none, pred_dm_B, batch_size=batch_size)
                    # Mask NaN where donor d did NOT recall item i (so mean donor averages strictly recalling donors!)
                    dm_donor_hits[d] = [float(hd[k]) if llm_data[d]["base_correct"][gi] == 1 else float("nan") for k, gi in enumerate(test_dm_3)]

                c_dm = _item_subset_centroid(test_dm_3)
                # B-space ensemble over recalling donors for DM
                z_ens_dm = np.zeros((len(test_dm_3), Zb_tr_c.shape[1]), dtype=np.float64)
                for pos, gi in enumerate(test_dm_3):
                    ok_ds = [d for d in donors if llm_data[d]["base_correct"][gi] == 1]
                    z_ens_dm[pos] = np.mean([dm_donor_mapped_B[d][pos] for d in ok_ds], axis=0)

                h_dm_c = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, test_dm_3, dm_ans, dm_none, mp_c_unif.transform(c_dm), batch_size=batch_size)
                h_dm_ens = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, test_dm_3, dm_ans, dm_none, z_ens_dm, batch_size=batch_size)
                h_dm_shuf = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, test_dm_3, dm_ans, dm_none, mp_c_shuf.transform(c_dm), batch_size=batch_size)

                mean_donor_per_item = [
                    float(np.nanmean([dm_donor_hits[d][k] for d in donors])) for k in range(len(test_dm_3))
                ]
                dm_res.update({
                    "centroid_hits": h_dm_c.tolist(),
                    "bspace_ens_hits": h_dm_ens.tolist(),
                    "shuffled_hits": h_dm_shuf.tolist(),
                    "donor_hits_masked": dm_donor_hits,
                    "mean_recalling_donor_hits": mean_donor_per_item,
                })
                print(
                    f"  [E1-DM {recip}] n_dm={len(test_dm_3)}/{len(test_miss_3)} | C*={h_dm_c.mean():.3f} "
                    f"| B_ens={h_dm_ens.mean():.3f} | mean_donor={np.mean(mean_donor_per_item):.3f} | shuf={h_dm_shuf.mean():.3f}",
                    flush=True,
                )

            # E4a: Hub-space geometric dark-memory detector (P0-4 Row 8 + P1-8)
            def _hub_detector_scores(m_ids: Sequence[int]) -> Dict[str, Any]:
                if not m_ids:
                    return {"miss_ids": [], "labels_is_dm": []}
                lbl = [int(dm_any_mask[i]) for i in m_ids]
                c_hub = _item_subset_centroid(m_ids)
                z_B_m = llm_data[recip]["H"][ell_B_canon][m_ids].astype(np.float64)
                z_B_in_hub = mp_B_to_hub.transform(z_B_m)
                # Hub-space angular similarity (centered around hub training mean mu_B of mp_B_to_hub)
                c_hub_c = l2_norm_rows(c_hub - mp_B_to_hub.mu_B[None, :])
                zb_hub_c = l2_norm_rows(z_B_in_hub - mp_B_to_hub.mu_B[None, :])
                score_hub_cos = np.sum(c_hub_c * zb_hub_c, axis=1)
                # Diagnostic B-space cosine
                c_in_B = mp_c_unif.transform(c_hub)
                score_b_cos = np.sum(l2_norm_rows(c_in_B - mp_c_unif.mu_B[None, :]) * l2_norm_rows(z_B_m - mp_c_unif.mu_B[None, :]), axis=1)
                neg_ent = -llm_data[recip]["entropy"][m_ids].astype(np.float64)
                knorm = np.linalg.norm(z_B_m, axis=1)
                return {
                    "miss_ids": list(m_ids),
                    "n_donors_recalled": [int(donor_recall_count[i]) for i in m_ids],
                    "labels_is_dm": lbl,
                    "score_hub_cos": score_hub_cos.tolist(),
                    "score_b_cos": score_b_cos.tolist(),
                    "score_neg_entropy": neg_ent.tolist(),
                    "score_key_norm": knorm.tolist(),
                    "auroc_hub_cos": compute_auroc(score_hub_cos, np.array(lbl)),
                    "auroc_b_cos": compute_auroc(score_b_cos, np.array(lbl)),
                    "auroc_neg_entropy": compute_auroc(neg_ent, np.array(lbl)),
                    "auroc_key_norm": compute_auroc(knorm, np.array(lbl)),
                }

            val_det = _hub_detector_scores(val_miss_3)
            test_det = _hub_detector_scores(test_miss_3)
            # Calibrate val signs strictly on val misses (P1-3 + P1-8)
            val_ent_auc = val_det.get("auroc_neg_entropy", float("nan"))
            val_norm_auc = val_det.get("auroc_key_norm", float("nan"))
            test_det["val_ent_sign"] = -1.0 if (math.isfinite(val_ent_auc) and val_ent_auc < 0.5) else 1.0
            test_det["val_norm_sign"] = -1.0 if (math.isfinite(val_norm_auc) and val_norm_auc < 0.5) else 1.0
            test_det["val_auroc_summary"] = {
                k: val_det.get(k, float("nan"))
                for k in ("auroc_hub_cos", "auroc_neg_entropy", "auroc_key_norm")
            }
            if test_miss_3:
                ent_or = max(test_det["auroc_neg_entropy"], 1.0 - test_det["auroc_neg_entropy"]) if math.isfinite(test_det["auroc_neg_entropy"]) else float("nan")
                print(
                    f"  [E4a {recip}] DM AUROC (n={len(test_miss_3)}): hub_cos={test_det['auroc_hub_cos']:.3f} "
                    f"vs oracle_ent={ent_or:.3f} (raw_neg_ent={test_det['auroc_neg_entropy']:.3f})",
                    flush=True,
                )

            e1_block = {
                "E1": {
                    "self_hits": hits_self.tolist(),
                    "mean_key_hits": hits_mean_key.tolist(),
                    "centroid_unif_hits": hits_centroid_unif.tolist(),
                    "centroid_wtd_hits": hits_centroid_wtd.tolist(),
                    "centroid_shuf_hits": hits_centroid_shuf.tolist(),
                    "bspace_ens_hits": hits_bspace_ens.tolist(),
                    "donors_matched_hits": hits_donors_matched,
                    "donors_maxrank_hits": hits_donors_maxrank,
                    "donors_opt_hits": hits_donors_opt,
                    "donors_mknn_hits": hits_donors_mknn,
                    "donors_shuffled_hits": hits_donors_shuffled,
                    "donors_rand_rot_hits": hits_donors_rand_rot,
                    "donors_same_rel_wrong_hits": hits_donors_same_rel_wrong,
                    "hub_chain_hits": hits_hub_chain,
                    "hub_unif_D": int(hub_unif.D_hub),
                    "hub_unif_gpa_residuals": hub_unif.gpa_residuals,
                    "dark_memories": dm_res,
                },
                "E4a": test_det,
            }
            _save_block_ck(block_dir, "B1_E1_E4a", e1_block, provenance)

        # ------------------------------------------------------------------ #
        # Block 2: E2 (Zero-Leakage Per-Fold LORFO + 3-Way LOTO + D & N Curves) (P1-7)
        # ------------------------------------------------------------------ #
        e2_block = _load_block_ck(block_dir, "B2_E2", provenance)
        if e2_block is None:
            Za_top_all = llm_data[top_donor]["H"][canon_layer[top_donor]].astype(np.float64)
            Zb_all = llm_data[recip]["H"][ell_B_canon].astype(np.float64)

            # Exploratory full-train D-sweep curve (retrieval vs causal on test_pairs_shared)
            test_d_curve: Dict[str, Any] = {}
            for D_val in D_SWEEP_GRID:
                mp_d = fit_procrustes_map(Za_top_all[train_shared], Zb_all[train_shared], D=D_val)
                ret_t = paired_retrieval_top1(mp_d.transform(Za_top_all[test_shared]), Zb_all[test_shared])
                h_dt = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb, tt, to, mp_d.transform(Za_top_all[ts]), batch_size=batch_size)
                test_d_curve[str(D_val)] = {"ret_top1": ret_t, "causal_acc": float(h_dt.mean()), "eff_rank": mp_d.effective_rank}

            # Helper for zero-leakage per-fold leave-one-group-out (used for 6-way LORFO & 3-way LOTO!)
            def _run_leave_one_group_out(group_field: str, groups: Sequence[str], seed_offset: int) -> Dict[str, Any]:
                maxrank_hits = np.full(n_test, np.nan, dtype=np.float64)
                dstar_hits = np.full(n_test, np.nan, dtype=np.float64)
                shuf_hits = np.full(n_test, np.nan, dtype=np.float64)
                indom_matched_hits = np.full(n_test, np.nan, dtype=np.float64)
                by_group: Dict[str, Any] = {}
                for g_idx, grp in enumerate(groups):
                    tr_out = [i for i in train_shared if items[i][group_field] != grp]
                    pos_in = [pos for pos, i in enumerate(tb) if items[i][group_field] == grp]
                    if not pos_in or len(tr_out) < 50:
                        continue
                    # Per-fold val pairs strictly EXCLUDING held-out group (zero fold leakage! P1-7)
                    val_out_pos = [p for p, i in enumerate(vb) if items[i][group_field] != grp]
                    vb_o = [vb[p] for p in val_out_pos]
                    vs_o = [vs[p] for p in val_out_pos]
                    vt_o = [vt[p] for p in val_out_pos]
                    vo_o = [vo[p] for p in val_out_pos]

                    # Per-fold donor selection strictly on val_out
                    best_d_fold = (-1.0, donors[0])
                    for d_cand_name in donors:
                        Zd_all = llm_data[d_cand_name]["H"][canon_layer[d_cand_name]].astype(np.float64)
                        mp_f = fit_procrustes_map(Zd_all[tr_out], Zb_all[tr_out], D=None)
                        hv = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, vb_o, vt_o, vo_o, mp_f.transform(Zd_all[vs_o]), batch_size=batch_size)
                        av = float(hv.mean())
                        if av > best_d_fold[0]:
                            best_d_fold = (av, d_cand_name)
                    donor_fold = best_d_fold[1]
                    Za_f = llm_data[donor_fold]["H"][canon_layer[donor_fold]].astype(np.float64)

                    # Per-fold D* selection strictly on val_out (zero fold leakage! P1-7)
                    val_d_fold: Dict[int, float] = {}
                    for D_val in D_SWEEP_GRID:
                        if D_val >= len(tr_out) - 1:
                            continue
                        mp_dv = fit_procrustes_map(Za_f[tr_out], Zb_all[tr_out], D=D_val)
                        hv = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, vb_o, vt_o, vo_o, mp_dv.transform(Za_f[vs_o]), batch_size=batch_size)
                        val_d_fold[D_val] = float(hv.mean())
                    d_star_fold = max(val_d_fold.keys(), key=lambda dv: val_d_fold[dv])

                    tb_g = [tb[p] for p in pos_in]
                    ts_g = [ts[p] for p in pos_in]
                    tt_g = [tt[p] for p in pos_in]
                    to_g = [to[p] for p in pos_in]

                    mp_mr = fit_procrustes_map(Za_f[tr_out], Zb_all[tr_out], D=None)
                    mp_ds = fit_procrustes_map(Za_f[tr_out], Zb_all[tr_out], D=d_star_fold)
                    mp_sh = fit_procrustes_map(Za_f[tr_out], Zb_all[tr_out], D=None, shuffle_seed=SEED + seed_offset + g_idx)

                    # Anchor-count-matched in-domain map (same N = len(tr_out) anchors drawn from ALL train_shared!)
                    rng_m = np.random.default_rng(SEED + seed_offset + 50 + g_idx)
                    tr_matched = [train_shared[int(k)] for k in rng_m.choice(len(train_shared), size=len(tr_out), replace=False)]
                    mp_in = fit_procrustes_map(Za_f[tr_matched], Zb_all[tr_matched], D=None)

                    hf = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb_g, tt_g, to_g, mp_mr.transform(Za_f[ts_g]), batch_size=batch_size)
                    hd = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb_g, tt_g, to_g, mp_ds.transform(Za_f[ts_g]), batch_size=batch_size)
                    hs = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb_g, tt_g, to_g, mp_sh.transform(Za_f[ts_g]), batch_size=batch_size)
                    hi = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb_g, tt_g, to_g, mp_in.transform(Za_f[ts_g]), batch_size=batch_size)

                    for k_i, p in enumerate(pos_in):
                        maxrank_hits[p] = float(hf[k_i])
                        dstar_hits[p] = float(hd[k_i])
                        shuf_hits[p] = float(hs[k_i])
                        indom_matched_hits[p] = float(hi[k_i])
                    by_group[grp] = {
                        "n_test": len(pos_in),
                        "n_train_out": len(tr_out),
                        "donor_fold": donor_fold,
                        "d_star_fold": int(d_star_fold),
                        "maxrank_eff_rank": int(mp_mr.effective_rank),
                        "maxrank_acc": float(hf.mean()),
                        "dstar_acc": float(hd.mean()),
                        "shuf_acc": float(hs.mean()),
                        "matched_indom_acc": float(hi.mean()),
                    }
                return {
                    "maxrank_hits": [None if math.isnan(x) else x for x in maxrank_hits],
                    "dstar_hits": [None if math.isnan(x) else x for x in dstar_hits],
                    "shuf_hits": [None if math.isnan(x) else x for x in shuf_hits],
                    "matched_indom_hits": [None if math.isnan(x) else x for x in indom_matched_hits],
                    "by_group": by_group,
                }

            lorfo_res = _run_leave_one_group_out("domain", DOMAINS, seed_offset=500)
            loto_res = _run_leave_one_group_out("entity_type", ENTITY_TYPES, seed_offset=550)

            # Anchor scaling curve
            anchor_curve: Dict[str, float] = {}
            for N_anc in N_ANCHOR_GRID:
                if N_anc > len(train_shared):
                    continue
                sub_tr = [train_shared[int(k)] for k in anc_perm[:N_anc]]
                mp_n = fit_procrustes_map(Za_top_all[sub_tr], Zb_all[sub_tr], D=min(256, N_anc - 1))
                hn = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb, tt, to, mp_n.transform(Za_top_all[ts]), batch_size=batch_size)
                anchor_curve[str(N_anc)] = float(hn.mean())

            e2_block = {
                "top_donor": top_donor,
                "test_d_curve": test_d_curve,
                "lorfo": lorfo_res,
                "loto_entity_type": loto_res,
                "anchor_curve": anchor_curve,
            }
            _save_block_ck(block_dir, "B2_E2", e2_block, provenance)
            mr_vals = [x for x in lorfo_res["maxrank_hits"] if x is not None]
            ds_vals = [x for x in lorfo_res["dstar_hits"] if x is not None]
            in_vals = [x for x in lorfo_res["matched_indom_hits"] if x is not None]
            lt_vals = [x for x in loto_res["maxrank_hits"] if x is not None]
            print(
                f"  [E2 {recip}] LORFO maxrank={np.mean(mr_vals):.3f} dstar={np.mean(ds_vals):.3f} "
                f"matched_indom={np.mean(in_vals):.3f} | LOTO(entity_type)={np.mean(lt_vals):.3f}",
                flush=True,
            )

        # ------------------------------------------------------------------ #
        # Block 3: E3 (Frozen Text Embedder -> Generative LLM Causal Steering)
        # ------------------------------------------------------------------ #
        e3_block = _load_block_ck(block_dir, "B3_E3", provenance)
        if e3_block is None:
            test_dm_ids = e1_block["E1"]["dark_memories"]["shared_dm_ids"]
            emb_test_res: Dict[str, Any] = {}
            for emode in ("E_subject", "E_context"):
                # Confirmatory H6 selection strictly over CONFIRMATORY_EMBEDDERS (bge_large, e5_large) (P0-4 Row 5!)
                best_ek = max(CONFIRMATORY_EMBEDDERS, key=lambda ek: emb_val_sel[f"{ek}__{emode}"]["val_acc"])
                emb_test_res[f"val_selected_confirmatory_{emode}"] = best_ek
                for ek in EMBEDDERS.keys():
                    lb_e = emb_val_sel[f"{ek}__{emode}"]["ell_B"]
                    Ea_tr = emb_data[ek][emode][train_shared].astype(np.float64)
                    Ea_ts = emb_data[ek][emode][ts].astype(np.float64)
                    Zb_tr_e = llm_data[recip]["H"][lb_e][train_shared].astype(np.float64)

                    mp_e = fit_procrustes_map(Ea_tr, Zb_tr_e, D=None)
                    mp_esh = fit_procrustes_map(Ea_tr, Zb_tr_e, D=None, shuffle_seed=SEED + 700)
                    he = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, lb_e, tb, tt, to, mp_e.transform(Ea_ts), batch_size=batch_size)
                    hesh = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, lb_e, tb, tt, to, mp_esh.transform(Ea_ts), batch_size=batch_size)

                    dm_e_hits: List[int] = []
                    if test_dm_ids:
                        Ea_dm = emb_data[ek][emode][test_dm_ids].astype(np.float64)
                        h_edm = run_batched_causal_swaps(
                            model, tokenizer, seqs, subj_idxs, lb_e,
                            test_dm_ids, [items[i]["object"] for i in test_dm_ids], [None] * len(test_dm_ids),
                            mp_e.transform(Ea_dm), batch_size=batch_size,
                        )
                        dm_e_hits = h_edm.tolist()

                    emb_test_res[f"{ek}__{emode}"] = {
                        "ell_B": int(lb_e),
                        "is_confirmatory_candidate": ek in CONFIRMATORY_EMBEDDERS,
                        "eff_rank": int(mp_e.effective_rank),
                        "acc": float(he.mean()),
                        "shuf_acc": float(hesh.mean()),
                        "hits": he.tolist(),
                        "shuf_hits": hesh.tolist(),
                        "dm_acc": float(np.mean(dm_e_hits)) if dm_e_hits else float("nan"),
                        "dm_hits": dm_e_hits,
                    }
            e3_block = emb_test_res
            _save_block_ck(block_dir, "B3_E3", e3_block, provenance)
            bs = e3_block["val_selected_confirmatory_E_subject"]
            bc = e3_block["val_selected_confirmatory_E_context"]
            print(
                f"  [E3 {recip}] subj({bs})={e3_block[bs+'__E_subject']['acc']:.3f} (shuf={e3_block[bs+'__E_subject']['shuf_acc']:.3f}) | "
                f"ctx({bc})={e3_block[bc+'__E_context']['acc']:.3f} (shuf={e3_block[bc+'__E_context']['shuf_acc']:.3f})",
                flush=True,
            )

        # ------------------------------------------------------------------ #
        # Block 4: E4b Causal Chained Swaps A -> B -> recip (12 triples per recip = 60 total!) (P0-4 Row 10)
        # ------------------------------------------------------------------ #
        e4b_block = _load_block_ck(block_dir, "B4_E4b_chains", provenance)
        if e4b_block is None:
            chain_res: Dict[str, Any] = {}
            for a in donors:
                Za_ts_c = llm_data[a]["H"][canon_layer[a]][ts].astype(np.float64)
                dir_acc = float(np.mean(e1_block["E1"]["donors_maxrank_hits"][a]))
                for b in donors:
                    if b == a:
                        continue
                    z_in_b = canon_pair_maps[(a, b)].transform(Za_ts_c)
                    z_in_c = canon_pair_maps[(b, recip)].transform(z_in_b)
                    h_ch = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb, tt, to, z_in_c, batch_size=batch_size)
                    ch_acc = float(h_ch.mean())
                    chain_res[f"{a}->{b}->{recip}"] = {
                        "direct_acc": dir_acc,
                        "chain_acc": ch_acc,
                        "drop": float(dir_acc - ch_acc),
                    }
            e4b_block = chain_res
            _save_block_ck(block_dir, "B4_E4b_chains", e4b_block, provenance)
            mean_drop = float(np.mean([v["drop"] for v in chain_res.values()]))
            print(f"  [E4b {recip}] 12 A->B->{recip} chains mean drop={mean_drop:+.4f}", flush=True)

        # ------------------------------------------------------------------ #
        # Block 5: E5a (Shell Geometry) & E5b (Anchor-Constrained CSLS-ICP, disjoint unpaired!) (P0-2, P1-6)
        # ------------------------------------------------------------------ #
        e5_block = _load_block_ck(block_dir, "B5_E5", provenance)
        if e5_block is None:
            Za_all = llm_data[top_donor]["H"][canon_layer[top_donor]].astype(np.float64)
            Zb_all = llm_data[recip]["H"][ell_B_canon].astype(np.float64)

            mp_top = fit_procrustes_map(Za_all[train_shared], Zb_all[train_shared], D=None)
            shell_res: Dict[str, Any] = {}
            for smode in ("global_s", "centered_shell", "full_shell", "unscaled"):
                hs = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb, tt, to, mp_top.transform(Za_all[ts], mode=smode), batch_size=batch_size)
                shell_res[smode] = {"acc": float(hs.mean()), "hits": hs.tolist()}

            # E5b: STRICT N=128 paired + STRICTLY DISJOINT unpaired halves u_ids_A and u_ids_B (P1-6!)
            if len(train_shared) < ICP_N_PAIRED + 256:
                icp_res: Dict[str, Any] = {
                    "skipped_underpowered": True,
                    "reason": f"train_shared={len(train_shared)} < {ICP_N_PAIRED + 256}",
                }
            else:
                p_ids = [train_shared[int(k)] for k in anc_perm[:ICP_N_PAIRED]]
                rem = [train_shared[int(k)] for k in anc_perm[ICP_N_PAIRED:]]
                half = len(rem) // 2
                u_ids_A = rem[:half]
                u_ids_B = rem[half:2 * half]
                assert set(p_ids).isdisjoint(set(u_ids_A))
                assert set(p_ids).isdisjoint(set(u_ids_B))
                assert set(u_ids_A).isdisjoint(set(u_ids_B)), "Unpaired clouds A and B MUST be disjoint items!"
                D_icp = min(ICP_D_CAP, len(u_ids_A) - 1, len(u_ids_B) - 1, Za_all.shape[1], Zb_all.shape[1])

                mp_raw128 = fit_procrustes_map(
                    Za_all[p_ids], Zb_all[p_ids], D=D_icp,
                    unpaired_A=Za_all[u_ids_A], unpaired_B=Zb_all[u_ids_B],
                )
                mp_csls_con, tele_csls_con = fit_semisupervised_csls_icp(
                    Za_all[p_ids], Zb_all[p_ids], Za_all[u_ids_A], Zb_all[u_ids_B],
                    D=D_icp, target_mode="csls", use_legality=True,
                )
                mp_csls_unc, tele_csls_unc = fit_semisupervised_csls_icp(
                    Za_all[p_ids], Zb_all[p_ids], Za_all[u_ids_A], Zb_all[u_ids_B],
                    D=D_icp, target_mode="csls", use_legality=False,
                )
                mp_nn_unc, tele_nn_unc = fit_semisupervised_csls_icp(
                    Za_all[p_ids], Zb_all[p_ids], Za_all[u_ids_A], Zb_all[u_ids_B],
                    D=D_icp, target_mode="nn", use_legality=False,
                )

                h_raw128 = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb, tt, to, mp_raw128.transform(Za_all[ts]), batch_size=batch_size)
                h_csls_con = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb, tt, to, mp_csls_con.transform(Za_all[ts]), batch_size=batch_size)
                h_csls_unc = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb, tt, to, mp_csls_unc.transform(Za_all[ts]), batch_size=batch_size)
                h_nn_unc = run_batched_causal_swaps(model, tokenizer, seqs, subj_idxs, ell_B_canon, tb, tt, to, mp_nn_unc.transform(Za_all[ts]), batch_size=batch_size)

                icp_res = {
                    "skipped_underpowered": False,
                    "N_paired": ICP_N_PAIRED,
                    "U_unpaired_A": len(u_ids_A),
                    "U_unpaired_B": len(u_ids_B),
                    "D_icp": int(D_icp),
                    "raw128_acc": float(h_raw128.mean()),
                    "csls_constrained_acc": float(h_csls_con.mean()),
                    "csls_unconstrained_acc": float(h_csls_unc.mean()),
                    "nn_unconstrained_acc": float(h_nn_unc.mean()),
                    "raw128_hits": h_raw128.tolist(),
                    "csls_constrained_hits": h_csls_con.tolist(),
                    "csls_unconstrained_hits": h_csls_unc.tolist(),
                    "nn_unconstrained_hits": h_nn_unc.tolist(),
                    "tele_csls_constrained": tele_csls_con,
                    "tele_csls_unconstrained": tele_csls_unc,
                    "tele_nn_unconstrained": tele_nn_unc,
                }

            e5_block = {"shell_geometry": shell_res, "csls_icp_low_anchor": icp_res}
            _save_block_ck(block_dir, "B5_E5", e5_block, provenance)
            print(
                f"  [E5 {recip}] shells: g={shell_res['global_s']['acc']:.3f} cs={shell_res['centered_shell']['acc']:.3f} "
                f"fs={shell_res['full_shell']['acc']:.3f} un={shell_res['unscaled']['acc']:.3f} | "
                f"E5b: raw128={icp_res.get('raw128_acc', float('nan')):.3f} csls_con={icp_res.get('csls_constrained_acc', float('nan')):.3f} "
                f"csls_unc={icp_res.get('csls_unconstrained_acc', float('nan')):.3f} nn_unc={icp_res.get('nn_unconstrained_acc', float('nan')):.3f}",
                flush=True,
            )

        rec_res = {
            "recipient": recip,
            "n_test_pairs": n_test,
            "test_pairs": test_pairs_shared,
            "selected_layers": sel,
            "E1": e1_block["E1"],
            "E2": e2_block,
            "E3": e3_block,
            "E4a": e1_block["E4a"],
            "E4b_chains": e4b_block,
            "E5": e5_block,
            "elapsed_s": round(time.time() - t_r, 1),
        }
        atomic_write_json(ck_path, {"provenance": provenance, "data": rec_res})
        recip_results[recip] = rec_res

        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        if cleanup_hf_cache:
            _maybe_cleanup_hf_cache(repo_id)

    # ---------------------------------------------------------------------- #
    # E4b: Matrix Holonomy across all 6 LLMs + Correlation with 60 Causal Chains
    # ---------------------------------------------------------------------- #
    all_llm_names = list(ALL_LLMS.keys())
    all6_ok = core_all_recalled & (llm_data["qwen25_1p5b"]["base_correct"] == 1)
    tr6 = [it["id"] for it in items if it["split"] == "train" and all6_ok[it["id"]]]
    holonomy_triples: List[Dict[str, Any]] = []
    triple_frob_map: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    if len(tr6) >= 150:
        for i in range(len(all_llm_names)):
            for j in range(i + 1, len(all_llm_names)):
                for k in range(j + 1, len(all_llm_names)):
                    a, b, c = all_llm_names[i], all_llm_names[j], all_llm_names[k]
                    Za = llm_data[a]["H"][canon_layer[a]][tr6].astype(np.float64)
                    Zb = llm_data[b]["H"][canon_layer[b]][tr6].astype(np.float64)
                    Zc = llm_data[c]["H"][canon_layer[c]][tr6].astype(np.float64)
                    t_256 = triangle_closure_metrics(Za, Zb, Zc, D=min(256, len(tr6) - 1))
                    t_max = triangle_closure_metrics(Za, Zb, Zc, D=min(1024, len(tr6) - 1, Za.shape[1], Zb.shape[1], Zc.shape[1]))
                    holonomy_triples.append({"triple": [a, b, c], "D256": t_256, "D_hi": t_max})
                    key_s = tuple(sorted((a, b, c)))
                    triple_frob_map[key_s] = {"frob_256": t_256["frob_residual"], "frob_hi": t_max["frob_residual"]}

    # Correlate holonomy with actual 60 ordered causal chains A -> B -> C AND at independent 10-triple level (N10)
    chain_hol_frob256, chain_hol_frobhi, chain_drops = [], [], []
    drops_by_triple: Dict[Tuple[str, str, str], List[float]] = collections.defaultdict(list)
    for recip in core_names:
        for cname, cinfo in recip_results[recip]["E4b_chains"].items():
            a, b, c = cname.split("->")
            key_s = tuple(sorted((a, b, c)))
            if key_s in triple_frob_map:
                chain_hol_frob256.append(triple_frob_map[key_s]["frob_256"])
                chain_hol_frobhi.append(triple_frob_map[key_s]["frob_hi"])
                chain_drops.append(cinfo["drop"])
                drops_by_triple[key_s].append(cinfo["drop"])
    t10_f256 = [triple_frob_map[k]["frob_256"] for k in sorted(drops_by_triple.keys())]
    t10_fhi = [triple_frob_map[k]["frob_hi"] for k in sorted(drops_by_triple.keys())]
    t10_drop = [float(np.mean(drops_by_triple[k])) for k in sorted(drops_by_triple.keys())]
    holonomy_chain_corr = {
        "n_chains": len(chain_drops),
        "n_distinct_triples": len(t10_drop),
        "mean_chain_drop": float(np.mean(chain_drops)) if chain_drops else float("nan"),
        "corr_10_triples_D256": pearson_and_spearman(t10_f256, t10_drop),
        "corr_10_triples_Dhi": pearson_and_spearman(t10_fhi, t10_drop),
        "corr_60_chains_D256": pearson_and_spearman(chain_hol_frob256, chain_drops),
        "corr_60_chains_Dhi": pearson_and_spearman(chain_hol_frobhi, chain_drops),
    }

    # ---------------------------------------------------------------------- #
    # Aggregate Cluster-Bootstrapped Confirmatory Stats (H1-H8, exact 9-test Holm!)
    # ---------------------------------------------------------------------- #
    pair_k_idx = np.arange(n_test, dtype=np.int64)

    def _nan_arr(seq: Sequence[Any]) -> np.ndarray:
        return np.array([float("nan") if x is None else float(x) for x in seq], dtype=np.float64)

    h1_c, h1_mean_d, h1_mean_opt, h1_ens, h1_best_d, h1_shuf, h1_cid = [], [], [], [], [], [], []
    h1_c_by_r, h1_ens_by_r, h1_best_by_r = {}, {}, {}

    h2_c, h2_mean_d, h2_ens, h2_shuf, h2_cid = [], [], [], [], []
    h2_c4, h2_mean_d4, h2_cid4 = [], [], []
    h3_dir, h3_hub, h3_cid = [], [], []
    h3_pair_ratios: List[Dict[str, Any]] = []

    h4_mr, h4_sh, h4_in, h4_ds, h4_cid = [], [], [], [], []
    h4_mr_by_r, h4_sh_by_r, h5_ds_by_r, h5_mr_by_r = {}, {}, {}, {}
    loto_mr, loto_sh, loto_in, loto_cid = [], [], [], []

    h6a_a, h6a_sh, h6a_cid, h6a_by_r, h6a_sh_by_r = [], [], [], {}, {}
    h6b_a, h6b_sh, h6b_cid, h6b_by_r, h6b_sh_by_r = [], [], [], {}, {}

    h7_records: Dict[str, Dict[str, Any]] = {}

    h8_con, h8_raw, h8_cunc, h8_nunc, h8_cid = [], [], [], [], []
    h8_con_by_r, h8_raw_by_r = {}, {}
    h8_any_skipped = False
    h8_any_zero_steps = False

    for recip in core_names:
        rr = recip_results[recip]
        e1 = rr["E1"]
        donors = sorted(e1["donors_matched_hits"].keys())

        c_arr = _nan_arr(e1["centroid_unif_hits"])
        ens_arr = _nan_arr(e1["bspace_ens_hits"])
        d_mat = np.array([e1["donors_matched_hits"][d] for d in donors], dtype=np.float64)
        d_opt_mat = np.array([e1["donors_opt_hits"][d] for d in donors], dtype=np.float64)
        best_d = max(donors, key=lambda d: rr["selected_layers"]["best_pair_layer"][d]["val_acc"])

        h1_c.append(c_arr)
        h1_mean_d.append(d_mat.mean(axis=0))
        h1_mean_opt.append(d_opt_mat.mean(axis=0))
        h1_ens.append(ens_arr)
        h1_best_d.append(_nan_arr(e1["donors_matched_hits"][best_d]))
        h1_shuf.append(_nan_arr(e1["centroid_shuf_hits"]))
        h1_cid.append(pair_k_idx)
        h1_c_by_r[recip] = c_arr
        h1_ens_by_r[recip] = ens_arr
        h1_best_by_r[recip] = _nan_arr(e1["donors_matched_hits"][best_d])

        # H2 dark memories (clustered by subject ID! Both >=3/4 primary and strict 4/4 subset, P0-4b!)
        dm = e1["dark_memories"]
        if dm.get("centroid_hits"):
            dm_c_v = _nan_arr(dm["centroid_hits"])
            dm_md_v = _nan_arr(dm["mean_recalling_donor_hits"])
            dm_ids_v = np.array(dm["shared_dm_ids"], dtype=np.int64)
            h2_c.append(dm_c_v)
            h2_mean_d.append(dm_md_v)
            h2_ens.append(_nan_arr(dm["bspace_ens_hits"]))
            h2_shuf.append(_nan_arr(dm["shuffled_hits"]))
            h2_cid.append(dm_ids_v)
            nd_arr = np.array(dm.get("n_donors_recalled", []), dtype=np.int64)
            m4 = (nd_arr == len(donors))
            if m4.any():
                h2_c4.append(dm_c_v[m4])
                h2_mean_d4.append(dm_md_v[m4])
                h2_cid4.append(dm_ids_v[m4])

        # H3 true O(M) hub chaining vs direct canonical max-rank across 20 pairs
        for d in donors:
            dir_v = _nan_arr(e1["donors_maxrank_hits"][d])
            hub_v = _nan_arr(e1["hub_chain_hits"][d])
            dir_acc = float(np.mean(dir_v))
            hub_acc = float(np.mean(hub_v))
            ratio = (hub_acc / dir_acc) if dir_acc > 0.0 else float("nan")
            h3_pair_ratios.append({"pair": f"{d}->{recip}", "dir_acc": dir_acc, "hub_acc": hub_acc, "retention": ratio})
            h3_dir.append(dir_v)
            h3_hub.append(hub_v)
            h3_cid.append(pair_k_idx)

        # H4 & H5 LORFO + LOTO
        lor = rr["E2"]["lorfo"]
        mr_v = _nan_arr(lor["maxrank_hits"])
        ds_v = _nan_arr(lor["dstar_hits"])
        sh_v = _nan_arr(lor["shuf_hits"])
        in_v = _nan_arr(lor["matched_indom_hits"])
        h4_mr.append(mr_v)
        h4_ds.append(ds_v)
        h4_sh.append(sh_v)
        h4_in.append(in_v)
        h4_cid.append(pair_k_idx)
        h4_mr_by_r[recip] = mr_v
        h4_sh_by_r[recip] = sh_v
        h5_ds_by_r[recip] = ds_v
        h5_mr_by_r[recip] = mr_v

        lot = rr["E2"]["loto_entity_type"]
        loto_mr.append(_nan_arr(lot["maxrank_hits"]))
        loto_sh.append(_nan_arr(lot["shuf_hits"]))
        loto_in.append(_nan_arr(lot["matched_indom_hits"]))
        loto_cid.append(pair_k_idx)

        # H6a & H6b Embedder -> LLM (val-selected strictly from CONFIRMATORY_EMBEDDERS)
        e3 = rr["E3"]
        es = e3[e3["val_selected_confirmatory_E_subject"] + "__E_subject"]
        ec = e3[e3["val_selected_confirmatory_E_context"] + "__E_context"]
        h6a_a.append(_nan_arr(es["hits"]))
        h6a_sh.append(_nan_arr(es["shuf_hits"]))
        h6a_cid.append(pair_k_idx)
        h6a_by_r[recip] = _nan_arr(es["hits"])
        h6a_sh_by_r[recip] = _nan_arr(es["shuf_hits"])

        h6b_a.append(_nan_arr(ec["hits"]))
        h6b_sh.append(_nan_arr(ec["shuf_hits"]))
        h6b_cid.append(pair_k_idx)
        h6b_by_r[recip] = _nan_arr(ec["hits"])
        h6b_sh_by_r[recip] = _nan_arr(ec["shuf_hits"])

        # H7 Dark-memory detector
        h7_records[recip] = rr["E4a"]

        # H8 CSLS-ICP (track N1 degeneracy!)
        e5b = rr["E5"]["csls_icp_low_anchor"]
        if e5b.get("skipped_underpowered", False):
            h8_any_skipped = True
        else:
            if int(e5b.get("tele_csls_constrained", {}).get("steps_accepted", 0)) == 0:
                h8_any_zero_steps = True
            h8_con.append(_nan_arr(e5b["csls_constrained_hits"]))
            h8_raw.append(_nan_arr(e5b["raw128_hits"]))
            h8_cunc.append(_nan_arr(e5b["csls_unconstrained_hits"]))
            h8_nunc.append(_nan_arr(e5b["nn_unconstrained_hits"]))
            h8_cid.append(pair_k_idx)
            h8_con_by_r[recip] = _nan_arr(e5b["csls_constrained_hits"])
            h8_raw_by_r[recip] = _nan_arr(e5b["raw128_hits"])

    # Compute cluster-bootstrapped statistics
    def _cat(lst: List[np.ndarray]) -> np.ndarray:
        return np.concatenate(lst) if lst else np.array([], dtype=np.float64)

    h3_ratios_finite = [r["retention"] for r in h3_pair_ratios if math.isfinite(r["retention"])]
    h3_dir_cat, h3_hub_cat, h3_cid_cat = _cat(h3_dir), _cat(h3_hub), _cat(h3_cid)
    h3_ni = cluster_bootstrap_diff(h3_dir_cat, h3_hub_cat, h3_cid_cat, alternative="less", margin=0.02, seed=SEED + 103)

    h4_mr_cat, h4_sh_cat, h4_in_cat, h4_cid_cat = _cat(h4_mr), _cat(h4_sh), _cat(h4_in), _cat(h4_cid)
    h4_valid = np.isfinite(h4_mr_cat) & np.isfinite(h4_in_cat)
    lorfo_ret_indom = float(np.mean(h4_mr_cat[h4_valid]) / max(float(np.mean(h4_in_cat[h4_valid])), EPS)) if h4_valid.any() else float("nan")

    loto_mr_cat, loto_sh_cat, loto_in_cat, loto_cid_cat = _cat(loto_mr), _cat(loto_sh), _cat(loto_in), _cat(loto_cid)
    loto_v = np.isfinite(loto_mr_cat) & np.isfinite(loto_in_cat)
    loto_ret = float(np.mean(loto_mr_cat[loto_v]) / max(float(np.mean(loto_in_cat[loto_v])), EPS)) if loto_v.any() else float("nan")

    if h8_any_skipped or not h8_con:
        h8_stat: Dict[str, Any] = {"skipped_underpowered": True, "degenerate_zero_steps": False, "diff": float("nan"), "p_value": 1.0}
    else:
        h8_stat = {
            "skipped_underpowered": False,
            "degenerate_zero_steps": h8_any_zero_steps,
            **cluster_bootstrap_diff(_cat(h8_con), _cat(h8_raw), _cat(h8_cid), alternative="greater", seed=SEED + 108),
            "mcnemar_stouffer": per_recipient_mcnemar_stouffer(h8_con_by_r, h8_raw_by_r),
            "csls_con_vs_csls_unc": cluster_bootstrap_diff(_cat(h8_con), _cat(h8_cunc), _cat(h8_cid), alternative="two-sided", seed=SEED + 118),
            "csls_unc_vs_nn_unc": cluster_bootstrap_diff(_cat(h8_cunc), _cat(h8_nunc), _cat(h8_cid), alternative="two-sided", seed=SEED + 128),
        }

    stats: Dict[str, Any] = {
        "H1_centroid_vs_mean_donor": cluster_bootstrap_diff(_cat(h1_c), _cat(h1_mean_d), _cat(h1_cid), alternative="greater", seed=SEED + 101),
        "H1_centroid_vs_mean_donor_opt_layer": cluster_bootstrap_diff(_cat(h1_c), _cat(h1_mean_opt), _cat(h1_cid), alternative="greater", seed=SEED + 111),
        "H1_vs_bspace_ensemble": {
            **cluster_bootstrap_diff(_cat(h1_c), _cat(h1_ens), _cat(h1_cid), alternative="two-sided", seed=SEED + 121),
            "mcnemar_stouffer": per_recipient_mcnemar_stouffer(h1_c_by_r, h1_ens_by_r),
        },
        "H1b_centroid_vs_val_best_donor": {
            **cluster_bootstrap_diff(_cat(h1_c), _cat(h1_best_d), _cat(h1_cid), alternative="greater", seed=SEED + 131),
            "mcnemar_stouffer": per_recipient_mcnemar_stouffer(h1_c_by_r, h1_best_by_r),
        },
        "H1_vs_shuffled_null": cluster_bootstrap_diff(_cat(h1_c), _cat(h1_shuf), _cat(h1_cid), alternative="greater", seed=SEED + 141),
        "H2_dm_centroid_vs_mean_donor": (
            cluster_bootstrap_diff(_cat(h2_c), _cat(h2_mean_d), _cat(h2_cid), alternative="greater", seed=SEED + 102)
            if h2_c else {"n_obs": 0, "n_clusters": 0, "diff": float("nan"), "p_value": 1.0}
        ),
        "H2_dm_strict_4of4": (
            cluster_bootstrap_diff(_cat(h2_c4), _cat(h2_mean_d4), _cat(h2_cid4), alternative="greater", seed=SEED + 122)
            if h2_c4 else {"n_obs": 0, "n_clusters": 0, "diff": float("nan"), "p_value": 1.0}
        ),
        "H2_dm_vs_bspace_ensemble": (
            cluster_bootstrap_diff(_cat(h2_c), _cat(h2_ens), _cat(h2_cid), alternative="two-sided", seed=SEED + 112)
            if h2_c else {"n_obs": 0, "n_clusters": 0, "diff": float("nan"), "p_value": 1.0}
        ),
        "H3_hub_vs_direct_noninferiority": {
            **h3_ni,
            "n_total_arms": len(h3_pair_ratios),
            "n_nonzero_dir_arms": len(h3_ratios_finite),
            "pooled_retention": float(np.mean(h3_hub_cat) / max(float(np.mean(h3_dir_cat)), EPS)) if h3_dir_cat.size else float("nan"),
            "median_retention": float(np.median(h3_ratios_finite)) if h3_ratios_finite else float("nan"),
            "min_retention": float(np.min(h3_ratios_finite)) if h3_ratios_finite else float("nan"),
            "per_arm": h3_pair_ratios,
        },
        "H4_lorfo_vs_shuffled": {
            **cluster_bootstrap_diff(h4_mr_cat, h4_sh_cat, h4_cid_cat, alternative="greater", seed=SEED + 104),
            "mcnemar_stouffer": per_recipient_mcnemar_stouffer(h4_mr_by_r, h4_sh_by_r),
            "matched_indom_acc": float(np.mean(h4_in_cat[h4_valid])) if h4_valid.any() else float("nan"),
            "lorfo_retention_of_matched_indom": lorfo_ret_indom,
        },
        "E2b_loto_entity_type_diagnostic": {
            **cluster_bootstrap_diff(loto_mr_cat, loto_sh_cat, loto_cid_cat, alternative="greater", seed=SEED + 114),
            "matched_indom_acc": float(np.mean(loto_in_cat[loto_v])) if loto_v.any() else float("nan"),
            "loto_retention_of_matched_indom": loto_ret,
        },
        "H5_lorfo_dstar_vs_maxrank": {
            **cluster_bootstrap_diff(_cat(h4_ds), h4_mr_cat, h4_cid_cat, alternative="two-sided", seed=SEED + 105),
            "mcnemar_stouffer": per_recipient_mcnemar_stouffer(h5_ds_by_r, h5_mr_by_r),
        },
        "H6a_emb_subject_vs_shuffled": {
            **cluster_bootstrap_diff(_cat(h6a_a), _cat(h6a_sh), _cat(h6a_cid), alternative="greater", seed=SEED + 106),
            "mcnemar_stouffer": per_recipient_mcnemar_stouffer(h6a_by_r, h6a_sh_by_r),
        },
        "H6b_emb_context_vs_shuffled": {
            **cluster_bootstrap_diff(_cat(h6b_a), _cat(h6b_sh), _cat(h6b_cid), alternative="greater", seed=SEED + 116),
            "mcnemar_stouffer": per_recipient_mcnemar_stouffer(h6b_by_r, h6b_sh_by_r),
        },
        "H7_dm_detector_hub_vs_oracle_entropy": cluster_bootstrap_macro_auroc_diff(
            h7_records, baseline_key="score_neg_entropy", baseline_mode="oracle", seed=SEED + 107
        ),
        "H7_dm_detector_strict_4of4": cluster_bootstrap_macro_auroc_diff(
            h7_records, baseline_key="score_neg_entropy", baseline_mode="oracle", min_donors_filter=4, seed=SEED + 137
        ),
        "H7_dm_detector_hub_vs_val_signed_entropy": cluster_bootstrap_macro_auroc_diff(
            h7_records, baseline_key="score_neg_entropy", baseline_mode="val_signed", val_sign_key="val_ent_sign", seed=SEED + 117
        ),
        "H7_dm_detector_hub_vs_oracle_norm": cluster_bootstrap_macro_auroc_diff(
            h7_records, baseline_key="score_key_norm", baseline_mode="oracle", seed=SEED + 127
        ),
        "H8_csls_icp_vs_raw128": h8_stat,
    }

    # Exact 9-test Holm-Bonferroni family matching PREREGISTRATION.md v1.1.0 (P0-4!)
    holm_family = {
        "H1": stats["H1_centroid_vs_mean_donor"]["p_value"],
        "H2": stats["H2_dm_centroid_vs_mean_donor"]["p_value"],
        "H3": stats["H3_hub_vs_direct_noninferiority"]["p_value"],
        "H4": stats["H4_lorfo_vs_shuffled"]["p_value"],
        "H5": stats["H5_lorfo_dstar_vs_maxrank"]["p_value"],
        "H6a": stats["H6a_emb_subject_vs_shuffled"]["p_value"],
        "H6b": stats["H6b_emb_context_vs_shuffled"]["p_value"],
        "H7": stats["H7_dm_detector_hub_vs_oracle_entropy"]["p_value"],
        "H8": stats["H8_csls_icp_vs_raw128"]["p_value"],
    }
    stats["holm_adjusted_p"] = holm_bonferroni(holm_family)
    decisions = decide_confirmatory(stats, gate_info)

    final = {
        "study": STUDY_VERSION,
        "provenance": provenance,
        "seed": SEED,
        "core_llms": CORE_LLMS,
        "extra_llms": EXTRA_LLMS,
        "embedders": EMBEDDERS,
        "confirmatory_embedders": CONFIRMATORY_EMBEDDERS,
        "canonical_layers": canon_layer,
        "shared_hub_all5_meta": {
            "D_hub": int(hub_all5.D_hub),
            "val_selected_grid_D": D_hub_all5,
            "gpa_residuals": hub_all5.gpa_residuals,
        },
        "power_gate": {k: v for k, v in gate_info.items() if k != "provenance"},
        "dataset_summary": {k: v for k, v in dataset.items() if k != "items"},
        "shared_pool_sizes": {"train": len(train_shared), "val": len(val_shared), "test": len(test_shared), "test_pairs": n_test},
        "confirmatory_stats": stats,
        "confirmatory_decisions": decisions,
        "holonomy_triples": holonomy_triples,
        "holonomy_chain_corr": holonomy_chain_corr,
        "per_recipient": recip_results,
        "total_eval_elapsed_s": round(time.time() - t_start, 1),
    }
    atomic_write_json(out_path, final, indent=2)

    print("\n=== CONFIRMATORY SUMMARY (9-TEST HOLM FAMILY & DECISIONS) ===", flush=True)
    for k in ("H1", "H2", "H3", "H4", "H5", "H6a", "H6b", "H7", "H8"):
        dec = decisions[k]
        print(f"  {k:4s} | Holm p={dec['holm_p']:.6f} | verdict={dec['verdict']:20s} | {dec.get('reason', '')}", flush=True)
    print(f"Saved full results -> {out_path}", flush=True)
    return final


# --------------------------------------------------------------------------- #
# Expanded Pure-CPU Smoke Test (--smoke) & Real-Tokenizer Verification
# --------------------------------------------------------------------------- #

def run_cpu_smoke_test(*, check_real_tokenizers: bool = False) -> None:
    """Verify every Opus P0/P1/P2 invariant on CPU before any GPU launch."""
    print("=== RUNNING EXPANDED PURE-CPU SMOKE TEST (v1.1.0) ===", flush=True)

    # 1. Article/quote answer normalization & lexical copy hygiene (P1-1)
    assert has_lexical_copy_leak("Apple A5", "Apple") is True
    assert has_lexical_copy_leak("Ferrari F40", "Ferrari") is True
    assert has_lexical_copy_leak("France", "Paris") is False
    assert match_generation(" New York, United States", "New York") is True
    assert match_generation(" New Jersey", "New York") is False
    assert match_generation(" Paris.", "Paris") is True
    assert match_generation(" Parisian", "Paris") is False
    assert match_generation(" a politician.", "politician") is True
    assert match_generation(" an engineer,", "engineer") is True
    assert match_generation(' "the United States"', "United States") is True
    assert match_generation(" The Netherlands.", "Netherlands") is True
    assert match_generation(" a New Jersey politician", "New York") is False
    print("  [1/7] P1-1 article/quote matching & lexical hygiene OK", flush=True)

    # 2. Zero-leakage splitting + collision-free derangement uniqueness (P0-3)
    synth_rows = []
    for r_idx, rid in enumerate(sorted(RELATION_SPECS.keys())):
        for j in range(30):
            synth_rows.append({
                "relation_id": rid,
                "subject": f"Entity_{r_idx}_{j}",
                "target_true": f"Target_{r_idx}_{j % 10}",
            })
    synth_rows.append({"relation_id": "P17", "subject": "Entity_0_0", "target_true": "OtherCountry"})
    synth_rows.append({"relation_id": "P176", "subject": "Ferrari F40", "target_true": "Ferrari"})
    ds = build_clean_dataset(synth_rows, seed=SEED)
    assert ds["rejected_lexical_copy"] == 1
    assert ds["n_total"] == len(RELATION_SPECS) * 30
    pairs = build_swap_pairs(ds["items"], [it["id"] for it in ds["items"] if it["split"] == "test"])
    assert len(pairs) > 50
    assert len(set(p[0] for p in pairs)) == len(pairs)
    assert len(set(p[1] for p in pairs)) == len(pairs)
    print(f"  [2/7] P0-3 collision-free derangement ({len(pairs)} unique 1-to-1 pairs) OK", flush=True)

    # 3. P0-1 Production-ratio N=600, d=4096 perturbation invariance test!
    t_svd0 = time.time()
    rng_p0 = np.random.default_rng(123)
    N_p0, d_p0, r_sig = 600, 4096, 64
    U_sig_a, _, _ = np.linalg.svd(rng_p0.standard_normal((d_p0, r_sig)), full_matrices=False)
    U_sig_b, _, _ = np.linalg.svd(rng_p0.standard_normal((d_p0, r_sig)), full_matrices=False)
    S_tr = rng_p0.standard_normal((N_p0, r_sig))
    S_te = rng_p0.standard_normal((32, r_sig))
    A_tr_big = S_tr @ U_sig_a.T + 0.05 * rng_p0.standard_normal((N_p0, d_p0))
    B_tr_big = S_tr @ U_sig_b.T + 0.05 * rng_p0.standard_normal((N_p0, d_p0))
    # Test keys explicitly have LARGE out-of-span components!
    A_te_big = S_te @ U_sig_a.T + 2.0 * rng_p0.standard_normal((32, d_p0))

    mp_big_1 = fit_procrustes_map(A_tr_big, B_tr_big, D=None)
    mp_big_2 = fit_procrustes_map(
        A_tr_big + 1e-12 * rng_p0.standard_normal(A_tr_big.shape),
        B_tr_big + 1e-12 * rng_p0.standard_normal(B_tr_big.shape),
        D=None,
    )
    dt_svd = time.time() - t_svd0
    pred_1 = mp_big_1.transform(A_te_big)
    pred_2 = mp_big_2.transform(A_te_big)
    max_pert_diff = float(np.max(np.abs(pred_1 - pred_2)))
    assert mp_big_1.effective_rank == N_p0 - 1, f"Expected rank {N_p0-1}, got {mp_big_1.effective_rank}"
    assert max_pert_diff < 1e-5, f"LAPACK null-space leak! 1e-12 perturbation caused {max_pert_diff} shift"
    print(f"  [3/7] P0-1 N=600,d=4096 thin partial-isometry (2 fits in {dt_svd:.2f}s, rank={mp_big_1.effective_rank}, pert_diff={max_pert_diff:.2e}) OK", flush=True)

    # 4. P1-4 Cross-fitted GPA centroid beats every single donor on noisy rotated manifold
    rng = np.random.default_rng(42)
    N_tr, N_te, D_true = 400, 150, 16
    C_true_tr = rng.standard_normal((N_tr, D_true))
    C_true_te = rng.standard_normal((N_te, D_true))
    dims = {"m0": 64, "m1": 80, "m2": 72, "m3": 96, "m4": 64}
    views_tr, views_te, views_te_clean = {}, {}, {}
    for m, d in dims.items():
        U, _, _ = np.linalg.svd(rng.standard_normal((d, D_true)), full_matrices=False)
        mu = rng.standard_normal(d) * 2.0
        scale = rng.uniform(0.8, 2.5)
        views_tr[m] = mu + scale * (C_true_tr @ U.T) + rng.standard_normal((N_tr, d)) * 0.6
        views_te_clean[m] = mu + scale * (C_true_te @ U.T)
        views_te[m] = views_te_clean[m] + rng.standard_normal((N_te, d)) * 0.6

    recip, donors = "m0", ["m1", "m2", "m3", "m4"]
    single_errs = []
    for d in donors:
        mp = fit_procrustes_map(views_tr[d], views_tr[recip], D=D_true)
        single_errs.append(float(np.mean(np.linalg.norm(mp.transform(views_te[d]) - views_te_clean[recip], axis=1))))
    hub_cf, mp_c_cf, _, _ = fit_crossfit_centroid_maps(
        {d: views_tr[d] for d in donors}, views_tr[recip], D_hub=D_true, k_folds=5
    )
    c_te = hub_cf.centroid({d: views_te[d] for d in donors})
    c_err = float(np.mean(np.linalg.norm(mp_c_cf.transform(c_te) - views_te_clean[recip], axis=1)))
    assert c_err < min(single_errs), f"Cross-fit centroid {c_err:.3f} failed to beat min single {min(single_errs):.3f}"
    # Shuffled null check
    mp_real = fit_procrustes_map(views_tr["m1"], views_tr["m0"], D=D_true)
    mp_shuf = fit_procrustes_map(views_tr["m1"], views_tr["m0"], D=D_true, shuffle_seed=99)
    assert paired_retrieval_top1(mp_real.transform(views_te["m1"]), views_te["m0"]) > 0.85
    assert paired_retrieval_top1(mp_shuf.transform(views_te["m1"]), views_te["m0"]) < 0.05
    print(f"  [4/7] P1-4 5-fold cross-fit centroid err={c_err:.3f} < single={[round(x,3) for x in single_errs]} OK", flush=True)

    # 5. P0-2, P1-6 & Opus R2 N1: Anchor-Constrained CSLS-ICP in BOTH adversarial binding regime
    # AND exact production regime N_paired=128, D=256, U=250 (must accept steps & differ from raw128!)
    A_p, B_p = views_tr["m1"][:24], views_tr["m0"][:24]
    A_u, B_u = views_tr["m1"][24:200], views_tr["m0"][200:376]
    B_u_adv = rng.standard_normal(B_u.shape) * 5.0
    mp_tight, tele_tight = fit_semisupervised_csls_icp(
        A_p, B_p, A_u, B_u_adv, D=D_true, target_mode="csls", use_legality=True,
        anchor_drop_tol=0.01, step_trust=0.25, anchor_weight=0.1,
    )
    mp_free, tele_free = fit_semisupervised_csls_icp(
        A_p, B_p, A_u, B_u_adv, D=D_true, target_mode="csls", use_legality=False,
        anchor_drop_tol=0.01, step_trust=0.25, anchor_weight=0.1,
    )
    assert tele_tight["legality_rejects"] > 0, f"Legality gate never fired! tele={tele_tight}"
    assert tele_tight["cos_anchor_final"] >= tele_tight["cos_floor"] - 1e-9, "Legality gate failed to uphold anchor floor!"
    assert tele_free["cos_anchor_final"] < tele_tight["cos_floor"], (
        f"Unconstrained ICP did not breach anchor floor on adversarial cloud: {tele_free} vs {tele_tight}"
    )

    # Production-regime N1 test: N_paired=128, D=256, U_A=250, U_B=250 (disjoint!)
    rng_n1 = np.random.default_rng(2026)
    N_n1_tot, d_n1, D_n1 = 660, 384, 256
    C_n1 = rng_n1.standard_normal((N_n1_tot, D_n1))
    Ua1, _, _ = np.linalg.svd(rng_n1.standard_normal((d_n1, D_n1)), full_matrices=False)
    Ub1, _, _ = np.linalg.svd(rng_n1.standard_normal((d_n1, D_n1)), full_matrices=False)
    Xa1 = C_n1 @ Ua1.T + 0.1 * rng_n1.standard_normal((N_n1_tot, d_n1))
    Xb1 = C_n1 @ Ub1.T + 0.1 * rng_n1.standard_normal((N_n1_tot, d_n1))
    Ap128, Bp128 = Xa1[:128], Xb1[:128]
    Au250, Bu250 = Xa1[128:378], Xb1[378:628]
    Xte1 = Xa1[628:]
    mp_raw128_s = fit_procrustes_map(Ap128, Bp128, D=256, unpaired_A=Au250, unpaired_B=Bu250)
    mp_con128_s, tele_prod = fit_semisupervised_csls_icp(
        Ap128, Bp128, Au250, Bu250, D=256, target_mode="csls", use_legality=True,
    )
    prod_diff = float(np.max(np.abs(mp_con128_s.transform(Xte1) - mp_raw128_s.transform(Xte1))))
    assert tele_prod["steps_accepted"] > 0, f"N1 regression! steps_accepted=0 at N=128,D=256: {tele_prod}"
    assert prod_diff > 0.05, f"N1 regression! constrained output equals raw128: diff={prod_diff}"
    print(
        f"  [5/7] P0-2/N1 legality binds (rejects={tele_tight['legality_rejects']}) & prod N=128,D=256 "
        f"(steps={tele_prod['steps_accepted']}, max_diff={prod_diff:.3f}) OK",
        flush=True,
    )

    # 6. P0-3 Cluster bootstrap & N11 exact weighted midrank AUROC verification
    rng_b = np.random.default_rng(77)
    K_syn = 200
    base_diff = rng_b.normal(0.05, 0.3, size=K_syn)
    a_rep = np.tile(base_diff, 5)
    b_rep = np.zeros_like(a_rep)
    cid_cluster = np.tile(np.arange(K_syn), 5)
    cid_naive = np.arange(5 * K_syn)
    st_clust = cluster_bootstrap_diff(a_rep, b_rep, cid_cluster, alternative="two-sided", n_boot=2000, seed=7)
    st_naive = cluster_bootstrap_diff(a_rep, b_rep, cid_naive, alternative="two-sided", n_boot=2000, seed=7)
    w_clust = st_clust["ci95"][1] - st_clust["ci95"][0]
    w_naive = st_naive["ci95"][1] - st_naive["ci95"][0]
    ratio_w = w_clust / max(w_naive, EPS)
    assert 1.9 < ratio_w < 2.6, f"Cluster CI ratio should be ~sqrt(5)=2.24, got {ratio_w:.3f}"
    mc = exact_mcnemar_p(np.array([1, 1, 1, 1, 1, 0, 1, 1, 1, 1]), np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0]))
    assert mc["a_only"] == 8 and mc["b_only"] == 0 and mc["p_two_sided"] < 0.01
    stouf = per_recipient_mcnemar_stouffer({"r1": [1, 1, 1, 1, 0], "r2": [1, 1, 1, 1, 0]}, {"r1": [0, 0, 0, 0, 0], "r2": [0, 0, 0, 0, 0]})
    assert stouf["stouffer_z"] > 2.0
    # Verify exact tie-safe equivalence between _fast_weighted_auroc and compute_auroc on replicated items!
    s_tie = np.array([0.1, 0.2, 0.2, 0.5, 0.5, 0.8])
    y_tie = np.array([0, 1, 0, 1, 0, 1], dtype=np.float64)
    w_tie = np.array([2, 3, 1, 2, 4, 1], dtype=np.int64)
    uniq_t, g_t = np.unique(s_tie, return_inverse=True)
    auc_fast = _fast_weighted_auroc(g_t, len(uniq_t), y_tie, w_tie.astype(np.float64))
    auc_rep = compute_auroc(np.repeat(s_tie, w_tie), np.repeat(y_tie.astype(np.int64), w_tie))
    assert abs(auc_fast - auc_rep) < 1e-12, f"Fast weighted AUROC mismatch: {auc_fast} vs {auc_rep}"
    h7_syn = {
        "r1": {
            "miss_ids": [1, 2, 3, 4, 5, 6],
            "labels_is_dm": [1, 1, 1, 0, 0, 0],
            "score_hub_cos": [0.9, 0.8, 0.7, 0.3, 0.2, 0.1],
            "score_neg_entropy": [0.1, 0.2, 0.3, 0.7, 0.8, 0.9],
            "val_ent_sign": -1.0,
        }
    }
    h7_or = cluster_bootstrap_macro_auroc_diff(h7_syn, baseline_mode="oracle", n_boot=200, seed=1)
    assert abs(h7_or["macro_auc_base"] - 1.0) < 1e-12 and abs(h7_or["diff"] - 0.0) < 1e-12
    print(f"  [6/7] P0-3/P1-8/N11 cluster CI ratio={ratio_w:.2f}, fast weighted AUROC exact, oracle H7 OK", flush=True)

    # 7. Real-tokenizer localization & joint candidate prefix tokenization check (P1-2 & P2)
    if check_real_tokenizers:
        from transformers import AutoTokenizer
        test_samples = [
            ("P36", "France", "Paris"),
            ("P106", "Barack Obama", "politician"),
            ("P176", "iPhone", "Apple"),
            ("P17", "The Hague", "Netherlands"),
            ("P159", "Acme Inc.", "New York"),
        ]
        for mk, repo in ALL_LLMS.items():
            tok = AutoTokenizer.from_pretrained(repo, use_fast=True)
            for rid, subj, obj in test_samples:
                tmpl = RELATION_SPECS[rid]["primary"]
                ids, si = locate_subject_last_token(tok, tmpl, subj)
                prompt = tmpl.format(subj)
                suf = tokenize_candidate_suffix(tok, prompt, ids, obj)
                assert len(suf) >= 1
            print(f"    [real tokenizer OK] {mk} ({repo})", flush=True)
        print("  [7/7] P1-2/P2 real-tokenizer localization & candidate prefix asserts OK", flush=True)
    else:
        print("  [7/7] (skipping HF real-tokenizer downloads; pass --smoke-tokenizers on GPU/HF host to verify)", flush=True)

    print("=== ALL PURE-CPU SMOKE TESTS PASSED ===", flush=True)


# --------------------------------------------------------------------------- #
# Entrypoint
# --------------------------------------------------------------------------- #

def load_counterfact_rows() -> List[Dict[str, Any]]:
    from datasets import load_dataset
    ds = load_dataset("NeelNanda/counterfact-tracing", split="train", revision=COUNTERFACT_HF_REVISION)
    return [dict(ds[i]) for i in range(len(ds))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run expanded CPU synthetic unit tests and exit.")
    ap.add_argument("--smoke-tokenizers", action="store_true", help="Also verify all 6 real HF tokenizers during --smoke.")
    ap.add_argument("--stage", choices=["data", "extract", "gate", "eval", "all"], default="all")
    ap.add_argument("--cache-dir", type=Path, default=Path("/content/platonic_centroid_cache"))
    ap.add_argument("--out", type=Path, default=Path("/content/platonic_centroid_causal_results.json"))
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--max-per-relation", type=int, default=DEFAULT_MAX_PER_RELATION)
    ap.add_argument("--cleanup-hf-cache", action="store_true", help="Purge HF model blob cache when free disk < 45 GB.")
    ap.add_argument("--skip-tokenizer-filter", action="store_true", help="Skip 6-tokenizer hygiene filter in --stage data (not for production).")
    ap.add_argument("--force-eval-on-gate-fail", action="store_true", help="Allow --stage eval/all even if train/test power gate thresholds fail.")
    args = ap.parse_args()

    if args.smoke:
        run_cpu_smoke_test(check_real_tokenizers=args.smoke_tokenizers)
        return

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    ds_path = args.cache_dir / "clean_dataset.json"

    need_build = True
    if ds_path.exists() and args.stage != "data":
        try:
            existing_ds = json.loads(ds_path.read_text())
            if (
                existing_ds.get("study_version") == STUDY_VERSION
                and existing_ds.get("hf_revision") == COUNTERFACT_HF_REVISION
                and existing_ds.get("max_per_relation") == args.max_per_relation
                and existing_ds.get("seed") == SEED
                and (args.skip_tokenizer_filter or existing_ds.get("tokenizer_filtered") is True)
            ):
                dataset = existing_ds
                need_build = False
                print(f"[dataset cache hit] {ds_path} (n_total={dataset['n_total']})", flush=True)
        except Exception:
            need_build = True

    if need_build:
        print(f"=== STAGE DATA: Loading NeelNanda/counterfact-tracing@{COUNTERFACT_HF_REVISION[:12]} ===", flush=True)
        raw_rows = load_counterfact_rows()
        toks_filter = None
        if not args.skip_tokenizer_filter:
            from transformers import AutoTokenizer
            print("  Loading all 6 LLM fast tokenizers for full-coverage cross-model hygiene (Opus R2 N3)...", flush=True)
            toks_filter = {mk: AutoTokenizer.from_pretrained(repo, use_fast=True) for mk, repo in ALL_LLMS.items()}
        dataset = build_clean_dataset(
            raw_rows, seed=SEED, max_per_relation=args.max_per_relation,
            tokenizers_for_filter=toks_filter,
        )
        atomic_write_json(ds_path, dataset)
        print(
            f"Dataset built: n_total={dataset['n_total']}, rejected_lexical={dataset['rejected_lexical_copy']}, "
            f"rejected_tokenizer={dataset['rejected_tokenizer_hygiene']}",
            flush=True,
        )
        for rid, sc in dataset["split_counts"].items():
            print(f"  {rid:6s} ({RELATION_SPECS[rid]['domain']:14s} / {RELATION_SPECS[rid]['entity_type']:14s}): {sc}", flush=True)

    ds_sha = file_sha256(ds_path)
    extract_prov = build_extract_provenance(dataset_sha=ds_sha)
    eval_prov = build_eval_provenance(args.max_per_relation, dataset_sha=ds_sha)
    print(
        f"[provenance] extract={extract_prov['extract_source_sha256'][:12]} "
        f"eval_script={eval_prov['script_sha256'][:12]} dataset={ds_sha[:12]}",
        flush=True,
    )

    if args.stage in ("extract", "all"):
        for mk, repo in ALL_LLMS.items():
            extract_llm_cache(
                mk, repo, dataset, args.cache_dir, extract_prov,
                batch_size=args.batch_size, cleanup_hf_cache=args.cleanup_hf_cache,
            )
        for ek, repo in EMBEDDERS.items():
            extract_embedder_cache(ek, repo, dataset, args.cache_dir, extract_prov)

    gate_info: Optional[Dict[str, Any]] = None
    if args.stage in ("gate", "eval", "all"):
        gate_info = run_power_gate(dataset, args.cache_dir, extract_prov)

    if args.stage in ("eval", "all"):
        assert gate_info is not None
        if (not gate_info["train_gate_ok"] or not gate_info["test_gate_ok"]) and not args.force_eval_on_gate_fail:
            print(
                "[POWER GATE HALT] train_gate_ok or test_gate_ok is False! "
                "Inspect power_gate.json before running --stage eval (or pass --force-eval-on-gate-fail).",
                flush=True,
            )
            sys.exit(2)
        run_eval_all(
            dataset, args.cache_dir, args.out, extract_prov, eval_prov, gate_info,
            batch_size=args.batch_size, cleanup_hf_cache=args.cleanup_hf_cache,
        )


if __name__ == "__main__":
    main()
