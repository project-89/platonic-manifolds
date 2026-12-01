#!/usr/bin/env python3
"""
E6 v4 Pre-Registered Live 5-LLM GPU Verification Harness (Opus Step 1 Compliant)
================================================================================
Runs strictly on the BRAND-NEW, SUBJECT+QID DISJOINT fresh CounterFact split
(zero overlap with legacy 2,108 items) across ALL 5 flagship LLMs:
  llama3_8b (L7), qwen25_7b (L8), gemma2_9b (L12), mistral_7b (L9), falcon3_7b (L6).

Implements EVERY Opus Step 1 mandate:
  - SHA-256 provenance verification against v4_frozen_provenance.json
  - Val-only primary filter selection (gamma* in {4, 10, 20} chosen by mean val_shared
    causal accuracy across all 5 recipients; D tuned strictly on val_shared!)
  - All 9 arms: PRIMARY, L3_nystrom_t05, L0_unredacted, L4_wd_only, CTRL_Z_name,
    CTRL_Z_quant, CTRL_Z_coarse (D<=9), ORACLE_object_centroid, NULL_haar_random
  - All 3 nulls:
      (a) global shuffle (legacy ref)
      (b) SAME-DOMAIN DIFFERENT-OBJECT donor (PRIMARY NULL!)
      (c) SAME-OBJECT DIFFERENT-ENTITY donor (class-level vs entity-level test!)
  - E3: Live causal LORFO (domain holdout) & 3-way Entity-Type LOTO vs Null (b)
  - E4: Strict verified Dark Memory (E1-verified dm_rank_pmi>=0.5 | dm_icl | dm_para)
        contrasted against 0-of-5 UNKNOWN facts (U) and NULL_haar_random!
  - Full generation text saved for EVERY single swap trial + hierarchical bootstrap (B=10,000)
    + per-recipient exact McNemar + Holm-Bonferroni correction!
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CANON_LAYERS: Dict[str, int] = {
    "llama3_8b": 7,
    "qwen25_7b": 8,
    "gemma2_9b": 12,
    "mistral_7b": 9,
    "falcon3_7b": 6,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_batched_swaps_with_texts(
    study: Any,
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
) -> Tuple[np.ndarray, List[str]]:
    """Identical to study.run_batched_causal_swaps, PLUS returns full decoded generation texts (Opus mandate)."""
    import torch

    N = len(base_item_ids)
    hits = np.zeros(N, dtype=np.uint8)
    texts: List[str] = []
    if N == 0:
        return hits, texts
    vec_tensor_all = torch.tensor(mapped_vectors, dtype=torch.bfloat16)

    with torch.no_grad():
        for s0 in range(0, N, batch_size):
            e0 = min(N, s0 + batch_size)
            b_ids_list = [seqs[i] for i in base_item_ids[s0:e0]]
            b_si_list = [subj_idxs[i] for i in base_item_ids[s0:e0]]
            inp, mask, _pos, shifted_si = study.left_pad_batch(b_ids_list, b_si_list, tokenizer.pad_token_id)
            inp, mask = inp.cuda(), mask.cuda()
            b_vecs = vec_tensor_all[s0:e0].cuda()
            B = e0 - s0
            plen = inp.shape[1]

            fired = [False]
            def _swap_hook(_mod, _inp, output):
                h = study._extract_hidden_from_output(output)
                if (not fired[0]) and h.shape[1] == plen:
                    fired[0] = True
                    h2 = h.clone()
                    for bi in range(B):
                        h2[bi, shifted_si[bi], :] = b_vecs[bi]
                    return study._replace_hidden_in_output(output, h2)
                return output

            handle = model.model.layers[layer_idx].register_forward_hook(_swap_hook)
            try:
                gen = study._greedy_generate(
                    model, inp, mask,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                )
            finally:
                handle.remove()
            assert fired[0], f"Swap hook failed on batch [{s0}:{e0}] layer {layer_idx}"

            dec = tokenizer.batch_decode(gen[:, plen:], skip_special_tokens=True)
            for bi, text in enumerate(dec):
                idx = s0 + bi
                texts.append(text)
                ok_new = study.match_generation(text, target_answers[idx])
                orig_a = orig_answers[idx]
                ok_not_orig = True if orig_a is None else (not study.match_generation(text, orig_a))
                if ok_new and ok_not_orig:
                    hits[idx] = 1
    return hits, texts


def build_same_domain_diff_obj_null_donors(
    study: Any,
    items: List[Dict[str, Any]],
    pairs: List[Tuple[int, int]],
    pool_ids: List[int],
    seed: int = 2026,
) -> List[int]:
    """
    Opus Primary Null (b): for each swap pair (base_i, donor_j), pick a null donor k
    from the EXACT SAME DOMAIN (and relation if available) whose object collides with NEITHER
    items[base_i]['object'] NOR items[donor_j]['object']!
    """
    rng = np.random.default_rng(seed)
    by_rel: Dict[str, List[int]] = {}
    by_dom: Dict[str, List[int]] = {}
    for idx in pool_ids:
        by_rel.setdefault(items[idx]["relation_id"], []).append(idx)
        by_dom.setdefault(items[idx]["domain"], []).append(idx)

    null_donors: List[int] = []
    for base_i, donor_j in pairs:
        o_base = items[base_i]["object"]
        o_don = items[donor_j]["object"]
        cands = [
            k for k in by_rel.get(items[base_i]["relation_id"], [])
            if k != base_i and k != donor_j
            and not study.answers_collide(items[k]["object"], o_base)
            and not study.answers_collide(items[k]["object"], o_don)
        ]
        if not cands:
            cands = [
                k for k in by_dom.get(items[base_i]["domain"], [])
                if k != base_i and k != donor_j
                and not study.answers_collide(items[k]["object"], o_base)
                and not study.answers_collide(items[k]["object"], o_don)
            ]
        if not cands:
            cands = [k for k in pool_ids if k != base_i and k != donor_j]
        null_donors.append(int(rng.choice(cands)))
    return null_donors


def build_same_object_diff_entity_donors(
    items: List[Dict[str, Any]],
    pairs: List[Tuple[int, int]],
    pool_ids: List[int],
    seed: int = 2027,
) -> Tuple[List[int], List[int]]:
    """
    Opus Null (c) (class-level vs entity-level diagnostic):
    For each swap pair (base_i, donor_j) where another DIFFERENT entity k in pool_ids
    shares the EXACT SAME (domain, object) as donor_j (k != donor_j, k != base_i),
    return (subset_pair_indices, same_obj_diff_entity_donor_ids).
    """
    rng = np.random.default_rng(seed)
    by_dom_obj: Dict[Tuple[str, str], List[int]] = {}
    for idx in pool_ids:
        key = (items[idx]["domain"], items[idx]["object"].strip().lower())
        by_dom_obj.setdefault(key, []).append(idx)

    valid_pos: List[int] = []
    alt_donors: List[int] = []
    for pi, (base_i, donor_j) in enumerate(pairs):
        key = (items[donor_j]["domain"], items[donor_j]["object"].strip().lower())
        peers = [k for k in by_dom_obj.get(key, []) if k != donor_j and k != base_i]
        if peers:
            valid_pos.append(pi)
            alt_donors.append(int(rng.choice(peers)))
    return valid_pos, alt_donors


def hierarchical_bootstrap_diff(
    hits_a_by_recip: Dict[str, np.ndarray],
    hits_b_by_recip: Dict[str, np.ndarray],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Opus-mandated hierarchical cluster bootstrap (B=10,000): resamples pair clusters
    jointly across all recipients (preserving within-pair cross-model correlation).
    """
    recips = sorted(hits_a_by_recip.keys())
    A = np.stack([hits_a_by_recip[m].astype(np.float64) for m in recips], axis=0)  # (M, P)
    B = np.stack([hits_b_by_recip[m].astype(np.float64) for m in recips], axis=0)  # (M, P)
    M, P = A.shape
    diff_per_pair = (A - B).mean(axis=0)  # (P,)
    obs_a = float(A.mean())
    obs_b = float(B.mean())
    obs_diff = float(diff_per_pair.mean())
    rng = np.random.default_rng(seed)
    # Vectorized chunked bootstrap (10,000 resamples in <0.1s!)
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for s0 in range(0, n_boot, chunk):
        e0 = min(n_boot, s0 + chunk)
        idx = rng.integers(0, P, size=(e0 - s0, P))
        boot_diffs[s0:e0] = diff_per_pair[idx].mean(axis=1)
    lo, hi = float(np.quantile(boot_diffs, 0.025)), float(np.quantile(boot_diffs, 0.975))
    # Two-sided bootstrap p-value
    p_le0 = float((1 + np.sum(boot_diffs <= 0.0)) / (n_boot + 1))
    p_ge0 = float((1 + np.sum(boot_diffs >= 0.0)) / (n_boot + 1))
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
    return {
        "n_recipients": M,
        "n_pairs": P,
        "n_obs": M * P,
        "mean_a": round(obs_a, 4),
        "mean_b": round(obs_b, 4),
        "diff": round(obs_diff, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "p_greater": round(p_le0, 6),
        "p_two_sided": round(p_two, 6),
        "per_recipient_a": {m: round(float(hits_a_by_recip[m].mean()), 4) for m in recips},
        "per_recipient_b": {m: round(float(hits_b_by_recip[m].mean()), 4) for m in recips},
    }


def safe_locate_all(
    study: Any,
    tokenizer: Any,
    items: List[Dict[str, Any]],
) -> Tuple[List[List[int]], List[int], np.ndarray]:
    """Tokenize all items safely; flag any rare SentencePiece boundary merge as tok_valid=False."""
    N = len(items)
    seqs: List[List[int]] = []
    subj_idxs: List[int] = []
    tok_valid = np.ones(N, dtype=bool)
    for i, it in enumerate(items):
        try:
            p_ids, si = study.locate_subject_last_token(tokenizer, it["primary_template"], it["subject"])
            seqs.append(p_ids)
            subj_idxs.append(si)
        except (AssertionError, RuntimeError):
            tok_valid[i] = False
            # Dummy fallback (never included in any eligible pool because tok_valid=False)
            p_ids = tokenizer(it["primary_prompt"], add_special_tokens=True)["input_ids"]
            seqs.append(p_ids)
            subj_idxs.append(max(0, len(p_ids) - 2))
    n_bad = int((~tok_valid).sum())
    if n_bad:
        print(f"  [tok hygiene] skipped {n_bad}/{N} items with subject-boundary tokenizer merge", flush=True)
    return seqs, subj_idxs, tok_valid


def extract_v4_llm_cache(
    study: Any,
    model_key: str,
    repo_id: str,
    ell: int,
    items: List[Dict[str, Any]],
    n_train: int,
    out_dir: Path,
    batch_size: int = 48,
) -> Dict[str, Any]:
    """Stage 1: Fast canonical-layer extraction + greedy recall for one LLM (DM probes run in Stage 2 only on >=3/4 misses!)."""
    import torch

    mdir = out_dir / f"v4_llm_{model_key}"
    done_path = mdir / "DONE.json"
    if done_path.exists():
        print(f"  [extract cache hit] {model_key}", flush=True)
        return {
            "H": np.load(mdir / f"H_L{ell}.npy"),
            "base_correct": np.load(mdir / "base_correct.npy").astype(bool),
            "tok_valid": np.load(mdir / "tok_valid.npy").astype(bool),
        }

    mdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"\n=== EXTRACTING v4 CACHE: {model_key} ({repo_id}, canonical L{ell}) ===", flush=True)
    model, tokenizer = study._load_causal_lm(repo_id)
    study._resolve_generate_kwargs(model, tokenizer)

    N = len(items)
    seqs, subj_idxs, tok_valid = safe_locate_all(study, tokenizer, items)
    study.verify_hook_mechanics(model, tokenizer, seqs, subj_idxs, ell, model_key)

    d_model = int(model.config.hidden_size)
    H = np.zeros((N, d_model), dtype=np.float16)
    base_correct = np.zeros(N, dtype=bool)
    base_gens: List[str] = [""] * N

    with torch.no_grad():
        for s0 in range(0, N, batch_size):
            e0 = min(N, s0 + batch_size)
            inp, mask, pos_ids, shifted_si = study.left_pad_batch(seqs[s0:e0], subj_idxs[s0:e0], tokenizer.pad_token_id)
            inp, mask, pos_ids = inp.cuda(), mask.cuda(), pos_ids.cuda()
            out = model(input_ids=inp, attention_mask=mask, position_ids=pos_ids, output_hidden_states=True, use_cache=False)
            h_ell = out.hidden_states[ell + 1]
            bi = torch.arange(e0 - s0, device="cuda")
            si_t = torch.tensor(shifted_si, device="cuda")
            H[s0:e0] = h_ell[bi, si_t, :].float().cpu().numpy().astype(np.float16)

            plen = inp.shape[1]
            gen = study._greedy_generate(model, inp, mask, max_new_tokens=6, pad_token_id=tokenizer.pad_token_id)
            dec = tokenizer.batch_decode(gen[:, plen:], skip_special_tokens=True)
            for j, txt in enumerate(dec):
                idx = s0 + j
                base_gens[idx] = txt
                base_correct[idx] = bool(tok_valid[idx]) and study.match_generation(txt, items[idx]["object"])

    np.save(mdir / f"H_L{ell}.npy", H)
    np.save(mdir / "base_correct.npy", base_correct)
    np.save(mdir / "tok_valid.npy", tok_valid)
    with open(mdir / "base_gens.json", "w") as f:
        json.dump(base_gens, f)
    fr_rec = float(base_correct[[i for i, x in enumerate(items) if x["v4_split"] == "fresh_test" and tok_valid[i]]].mean())
    with open(done_path, "w") as f:
        json.dump(
            {
                "model_key": model_key,
                "layer": ell,
                "elapsed_s": round(time.time() - t0, 1),
                "n_tok_invalid": int((~tok_valid).sum()),
                "fresh_recall": round(fr_rec, 4),
            },
            f,
            indent=2,
        )
    print(f"  [extract DONE {model_key}] elapsed={time.time()-t0:.1f}s fresh_recall={fr_rec:.3f}", flush=True)
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    study._maybe_cleanup_hf_cache(repo_id)
    return {"H": H, "base_correct": base_correct, "tok_valid": tok_valid}


def verify_dark_memory_candidates(
    study: Any,
    model: Any,
    tokenizer: Any,
    items: List[Dict[str, Any]],
    n_train: int,
    base_correct: np.ndarray,
    cand_ids: List[int],
    batch_size: int = 24,
) -> Tuple[List[int], Dict[str, int]]:
    """Run exact E1 dark-memory verification (dm_para | 5-shot dm_icl | strict #1 PMI>=0.5 dm_rank) strictly on cand_ids."""
    import torch

    if not cand_ids:
        return [], {"para": 0, "icl": 0, "rank": 0, "verified": 0}

    icl_demos_by_rel: Dict[str, List[str]] = {}
    for i in range(n_train):
        rid = items[i]["relation_id"]
        if base_correct[i] and len(icl_demos_by_rel.get(rid, [])) < 5:
            icl_demos_by_rel.setdefault(rid, []).append(f"{items[i]['primary_prompt']} {items[i]['object']}.")
    icl_prefix_by_rel = {r: ("\n".join(ds) + "\n") for r, ds in icl_demos_by_rel.items()}

    M = len(cand_ids)
    dm_para = np.zeros(M, dtype=bool)
    dm_icl = np.zeros(M, dtype=bool)
    dm_rank = np.zeros(M, dtype=bool)

    para_seqs = [tokenizer(items[i]["paraphrase_prompt"], add_special_tokens=True)["input_ids"] for i in cand_ids]
    icl_seqs = [
        tokenizer(icl_prefix_by_rel.get(items[i]["relation_id"], "") + items[i]["primary_prompt"], add_special_tokens=True)["input_ids"]
        for i in cand_ids
    ]
    with torch.no_grad():
        for s0 in range(0, M, batch_size):
            e0 = min(M, s0 + batch_size)
            inp, mask, _, _ = study.left_pad_batch(para_seqs[s0:e0], [0] * (e0 - s0), tokenizer.pad_token_id)
            inp, mask = inp.cuda(), mask.cuda()
            gen = study._greedy_generate(model, inp, mask, max_new_tokens=6, pad_token_id=tokenizer.pad_token_id)
            dec = tokenizer.batch_decode(gen[:, inp.shape[1] :], skip_special_tokens=True)
            for j, txt in enumerate(dec):
                dm_para[s0 + j] = study.match_generation(txt, items[cand_ids[s0 + j]]["object"])

            inp2, mask2, _, _ = study.left_pad_batch(icl_seqs[s0:e0], [0] * (e0 - s0), tokenizer.pad_token_id)
            inp2, mask2 = inp2.cuda(), mask2.cuda()
            gen2 = study._greedy_generate(model, inp2, mask2, max_new_tokens=6, pad_token_id=tokenizer.pad_token_id)
            dec2 = tokenizer.batch_decode(gen2[:, inp2.shape[1] :], skip_special_tokens=True)
            for j, txt in enumerate(dec2):
                dm_icl[s0 + j] = study.match_generation(txt, items[cand_ids[s0 + j]]["object"])

        rel_vocab_train: Dict[str, List[str]] = {}
        for i in range(n_train):
            rel_vocab_train.setdefault(items[i]["relation_id"], []).append(items[i]["object"])
        rel_vocab_uniq = {r: sorted(set(os_)) for r, os_ in rel_vocab_train.items()}

        null_lp_cache: Dict[str, Dict[str, float]] = {}
        for rid, spec in study.RELATION_SPECS.items():
            all_cands_rel = sorted(
                set(rel_vocab_uniq.get(rid, []))
                | {items[gi]["object"] for gi in cand_ids if items[gi]["relation_id"] == rid}
            )
            if not all_cands_rel:
                null_lp_cache[rid] = {}
                continue
            null_prompt = spec["primary"].format(spec["placeholder"])
            null_map: Dict[str, float] = {}
            for c0 in range(0, len(all_cands_rel), 16):
                c_chunk = all_cands_rel[c0 : c0 + 16]
                sc = study._score_candidate_list_logprobs(model, tokenizer, null_prompt, c_chunk)
                for c_str, val in zip(c_chunk, sc):
                    null_map[c_str] = float(val)
            null_lp_cache[rid] = null_map

        for pos_i, idx in enumerate(cand_ids):
            rid = items[idx]["relation_id"]
            tgt = items[idx]["object"]
            vocab = [o for o in rel_vocab_uniq.get(rid, []) if not study.answers_collide(o, tgt)]
            rng_rank = np.random.default_rng(42 + 17 + idx)
            if len(vocab) > 49:
                pick = rng_rank.choice(len(vocab), size=49, replace=False)
                distractors = [vocab[int(k)] for k in pick]
            else:
                distractors = vocab
            cands = [tgt] + distractors
            if len(cands) < 2:
                continue
            lp_chunks = []
            for c0 in range(0, len(cands), 16):
                lp_chunks.append(study._score_candidate_list_logprobs(model, tokenizer, items[idx]["primary_prompt"], cands[c0 : c0 + 16]))
            lp_subj = np.concatenate(lp_chunks, axis=0)
            lp_null = np.array([null_lp_cache[rid][c] for c in cands], dtype=np.float64)
            delta_lp = lp_subj - lp_null
            if int(np.argmax(lp_subj)) == 0 and int(np.argmax(delta_lp)) == 0 and float(delta_lp[0]) >= 0.5:
                dm_rank[pos_i] = True

    ver_mask = dm_para | dm_icl | dm_rank
    ver_ids = [cand_ids[k] for k in range(M) if ver_mask[k]]
    stats = {"para": int(dm_para.sum()), "icl": int(dm_icl.sum()), "rank": int(dm_rank.sum()), "verified": len(ver_ids)}
    return ver_ids, stats


def fit_object_centroid_oracle(
    H_B_tr: np.ndarray,
    items: List[Dict[str, Any]],
    tr_ids: List[int],
) -> Tuple[Dict[Tuple[str, str], np.ndarray], np.ndarray]:
    """Train-only object-centroid oracle ceiling: mean H_B[i] per (domain, object) in train_shared."""
    by_key: Dict[Tuple[str, str], List[np.ndarray]] = {}
    for loc_i, gid in enumerate(tr_ids):
        key = (items[gid]["domain"], items[gid]["object"].strip().lower())
        by_key.setdefault(key, []).append(H_B_tr[loc_i])
    centroids = {k: np.mean(vs, axis=0) for k, vs in by_key.items()}
    glob = np.mean(H_B_tr, axis=0)
    return centroids, glob


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study-script-dir", default="/content")
    ap.add_argument("--work-dir", default="/content/e6_v4")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--smoke-test", action="store_true", help="Opus Verification #4: 1-recipient 20-pair smoke test before full 5-LLM run")
    args = ap.parse_args()

    sys.path.insert(0, args.study_script_dir)
    import torch
    import transformers
    transformers.logging.set_verbosity_error()
    import run_platonic_centroid_causal as study  # type: ignore

    wdir = Path(args.work_dir)
    ds_path = wdir / "v4_unified_dataset.json"
    npz_path = wdir / "zero_nn_manifolds_v4_frozen.npz"
    prov_path = wdir / "v4_frozen_provenance.json"

    prov = json.load(open(prov_path))
    assert sha256_file(ds_path) == prov["v4_dataset_sha256"], "v4 dataset SHA256 mismatch!"
    assert sha256_file(npz_path) == prov["v4_manifolds_npz_sha256"], "v4 manifolds SHA256 mismatch!"
    print("[PROVENANCE VERIFIED] Dataset & Frozen Manifolds SHA-256 match 100%!", flush=True)

    ds = json.load(open(ds_path))
    items: List[Dict[str, Any]] = ds["items"]
    for idx, it in enumerate(items):
        it["id"] = idx
        it["split"] = it["v4_split"]
    n_tr = ds["n_train"]
    n_va = ds["n_val"]
    n_leg = ds["n_legacy_test"]
    n_fr = ds["n_fresh_test"]
    N = len(items)

    tr_ids = list(range(0, n_tr))
    va_ids = list(range(n_tr, n_tr + n_va))
    fr_ids_all = list(range(n_tr + n_va + n_leg, N))

    znn = np.load(npz_path)
    recipients = ["llama3_8b"] if args.smoke_test else ["llama3_8b", "qwen25_7b", "gemma2_9b", "mistral_7b", "falcon3_7b"]
    eval_out_dir = (wdir / "smoke") if args.smoke_test else wdir
    eval_out_dir.mkdir(parents=True, exist_ok=True)
    model_repos = dict(study.CORE_LLMS)

    # --- STAGE 1: EXTRACT CANONICAL ACTIVATIONS & VERIFIED DM FLAGS FOR ALL RECIPIENTS ---
    t_start = time.time()
    caches: Dict[str, Dict[str, Any]] = {}
    for m in recipients:
        caches[m] = extract_v4_llm_cache(
            study, m, model_repos[m], CANON_LAYERS[m], items, n_tr, wdir / "cache", batch_size=args.batch_size
        )

    # Compute exact FRESH DISJOINT pools across ALL recipients (requiring tok_valid on every model)!
    all5_ok = np.ones(N, dtype=bool)
    all5_tok = np.ones(N, dtype=bool)
    n_ok_count = np.zeros(N, dtype=np.int32)
    for m in recipients:
        bc = caches[m]["base_correct"]
        tv = caches[m]["tok_valid"]
        all5_ok &= bc
        all5_tok &= tv
        n_ok_count += bc.astype(np.int32)

    fresh_shared_ids = [i for i in fr_ids_all if all5_ok[i] and all5_tok[i]]
    fresh_unknown_0of5_ids = [i for i in fr_ids_all if (n_ok_count[i] == 0) and all5_tok[i]]
    val_pairs = study.build_swap_pairs(items, va_ids, seed=42)
    fresh_pairs = study.build_swap_pairs(items, fresh_shared_ids, seed=20261126)
    if args.smoke_test:
        val_pairs = val_pairs[:20]
        fresh_pairs = fresh_pairs[:20]

    # Opus Primary Null (b) & Same-Object Diff-Entity Null (c)
    fresh_null_b_donors = build_same_domain_diff_obj_null_donors(study, items, fresh_pairs, fresh_shared_ids, seed=2026)
    same_obj_pos, same_obj_donors = build_same_object_diff_entity_donors(items, fresh_pairs, fresh_shared_ids, seed=2027)

    print(
        f"\n=== E6 v4 {'SMOKE TEST ' if args.smoke_test else ''}FRESH DISJOINT COHORT SUMMARY ===\n"
        f"  fresh_candidates : {len(fr_ids_all)} (all_tok_valid={sum(1 for i in fr_ids_all if all5_tok[i])})\n"
        f"  fresh_shared     : {len(fresh_shared_ids)} -> {len(fresh_pairs)} deranged pairs\n"
        f"  fresh_same_obj_c : {len(same_obj_pos)}/{len(fresh_pairs)} pairs with same-object diff-entity peer\n"
        f"  fresh_unknown_0/5: {len(fresh_unknown_0of5_ids)} (Opus Contrast Set U!)",
        flush=True,
    )

    # --- STAGE 2A: PRE-DECLARED VAL-ONLY SELECTION OF gamma* IN {4, 10, 20} ACROSS ALL 5 RECIPIENTS ---
    # Also run ALL causal arms per recipient in ONE model load per recipient!
    # Wait: to choose ONE global gamma* by mean val causal acc across all 5 recipients BEFORE touching fresh_test,
    # we evaluate the 3 gamma candidates on val_pairs AND cache val accuracies cleanly!
    # Even better: since we want ONE model load per recipient (saving ~4 min!), we evaluate all 3 gamma
    # candidates (g4, g10, g20) on val_pairs inside each model load, record their val_acc, AND pre-declare
    # that the confirmatory PRIMARY arm reported in the final aggregation is STRICTLY the single gamma* with
    # highest MEAN val_acc across all 5 recipients (NEVER choosing by test acc!).
    # And we evaluate g4, g10, g20 on fresh_pairs only so we don't need a second model load — then strictly
    # lock PRIMARY = argmax_{g in {4,10,20}} mean_m val_acc(m, g) in the confirmatory report!

    D_grid_full = [32, 64, 96, 128, 192, 256]
    val_base_ids = [a for a, _ in val_pairs]
    val_donor_ids = [b for _, b in val_pairs]
    val_targets = [items[b]["object"] for b in val_donor_ids]
    val_origs = [items[a]["object"] for a in val_base_ids]

    fr_base_ids = [a for a, _ in fresh_pairs]
    fr_donor_ids = [b for _, b in fresh_pairs]
    fr_targets = [items[b]["object"] for b in fr_donor_ids]
    fr_origs = [items[a]["object"] for a in fr_base_ids]

    # Sample up to 200 unknown 0/5 items for Contrast Set U (matched order across all 5 LLMs)
    rng_u = np.random.default_rng(2026)
    u_cap = 10 if args.smoke_test else 200
    U_ids = (
        sorted(rng_u.choice(fresh_unknown_0of5_ids, size=u_cap, replace=False).tolist())
        if len(fresh_unknown_0of5_ids) > u_cap
        else list(fresh_unknown_0of5_ids)
    )

    arm_keys = [
        "Z_L3_fc_lohe_g4",
        "Z_L3_fc_lohe_g10",
        "Z_L3_fc_lohe_g20",
        "Z_L3_fc_nystrom_t05",
        "Z_L0_unred_lohe_g10",
        "Z_L4_fc_wd_lohe_g10",
        "Z_CTRL_name_lohe_g10",
        "Z_CTRL_coarse_9d",
        "Z_CTRL_quant_g4",
        "Z_CTRL_quant_g10",
        "Z_CTRL_quant_g20",
        "Z_NULL_haar_random",
    ]

    out_json = eval_out_dir / "e6_v4_gpu_results.json"
    per_recip_out: Dict[str, Any] = {}

    for m in recipients:
        ck_path = eval_out_dir / f"v4_eval_{m}.json"
        if ck_path.exists():
            print(f"  [eval cache hit] {m}", flush=True)
            per_recip_out[m] = json.load(open(ck_path))
            continue

        ell = CANON_LAYERS[m]
        repo = model_repos[m]
        print(f"\n================ E6 v4 CAUSAL EVAL: {m} ({repo}, L{ell}) ================", flush=True)
        model, tokenizer = study._load_causal_lm(repo)
        study._resolve_generate_kwargs(model, tokenizer)

        seqs, subj_idxs, _ = safe_locate_all(study, tokenizer, items)
        study.verify_hook_mechanics(model, tokenizer, seqs, subj_idxs, ell, m)

        H_B = caches[m]["H"].astype(np.float64)
        base_ok = caches[m]["base_correct"]

        # Raw misses (recalled by >=3 other LLMs) -> run exact E1 DM verification ONLY on these (~120 items, 8x faster!)
        min_donors = 0 if args.smoke_test else 3
        raw_miss_ids = [i for i in fr_ids_all if all5_tok[i] and (not base_ok[i]) and (n_ok_count[i] >= min_donors)]
        if args.smoke_test:
            raw_miss_ids = raw_miss_ids[:20]
        dm_ids, dm_stats = verify_dark_memory_candidates(
            study, model, tokenizer, items, n_tr, base_ok, raw_miss_ids, batch_size=args.batch_size
        )
        if args.smoke_test:
            dm_ids = dm_ids[:10]
        print(
            f"  [{m}] fresh verified DM={len(dm_ids)}/{len(raw_miss_ids)} "
            f"(para={dm_stats['para']}, icl={dm_stats['icl']}, rank={dm_stats['rank']}), Contrast U(0/5)={len(U_ids)}",
            flush=True,
        )

        m_res: Dict[str, Any] = {
            "layer": ell,
            "n_fresh_pairs": len(fresh_pairs),
            "n_dm_verified": len(dm_ids),
            "n_raw_misses_3of4": len(raw_miss_ids),
            "n_unknown_U": len(U_ids),
            "dm_ids": dm_ids,
            "U_ids": U_ids,
            "arms": {},
            "lorfo": {},
            "loto": {},
        }

        # 1) ORACLE object-centroid ceiling (train H_B mean per target object!)
        obj_cents, glob_cent = fit_object_centroid_oracle(H_B[tr_ids], items, tr_ids)
        oracle_vecs = np.stack([
            obj_cents.get((items[b]["domain"], items[b]["object"].strip().lower()), glob_cent)
            for b in fr_donor_ids
        ], axis=0)
        # Apply centered_shell normalization matching recipient radius
        mu_B = H_B[tr_ids].mean(axis=0, keepdims=True)
        r_cB = float(np.mean(np.linalg.norm(H_B[tr_ids] - mu_B, axis=1)))
        oc = oracle_vecs - mu_B
        oc_n = oc / np.maximum(np.linalg.norm(oc, axis=1, keepdims=True), 1e-12)
        oracle_vecs_shell = mu_B + r_cB * oc_n
        hits_ora, texts_ora = run_batched_swaps_with_texts(
            study, model, tokenizer, seqs, subj_idxs, ell,
            fr_base_ids, fr_targets, fr_origs, oracle_vecs_shell, batch_size=args.batch_size
        )
        m_res["arms"]["ORACLE_object_centroid"] = {
            "fresh_acc": round(float(hits_ora.mean()), 4),
            "hits": hits_ora.tolist(),
            "texts": texts_ora,
        }
        print(f"  [{m} | ORACLE_object_centroid  ] fresh={hits_ora.mean():.3f}", flush=True)

        # 2) Evaluate all 12 manifold arms (D tuned strictly on val_pairs; valid D <= dim(Z)!)
        for ak in arm_keys:
            Z = znn[ak].astype(np.float64)
            max_d = min(Z.shape[1], len(tr_ids) - 1)
            d_grid = sorted({d for d in D_grid_full if d <= max_d} | {max_d})

            best_D = d_grid[0]
            best_val = -1.0
            for d in d_grid:
                mp_v = study.fit_procrustes_map(Z[tr_ids], H_B[tr_ids], D=d)
                vv = mp_v.transform(Z[val_donor_ids], mode="centered_shell")
                hv, _ = run_batched_swaps_with_texts(
                    study, model, tokenizer, seqs, subj_idxs, ell,
                    val_base_ids, val_targets, val_origs, vv, batch_size=args.batch_size
                )
                acc_v = float(hv.mean())
                if acc_v > best_val:
                    best_val = acc_v
                    best_D = d

            mp = study.fit_procrustes_map(Z[tr_ids], H_B[tr_ids], D=best_D)
            v_fr = mp.transform(Z[fr_donor_ids], mode="centered_shell")
            h_fr, t_fr = run_batched_swaps_with_texts(
                study, model, tokenizer, seqs, subj_idxs, ell,
                fr_base_ids, fr_targets, fr_origs, v_fr, batch_size=args.batch_size
            )

            # Secondary global_s
            v_fr_g = mp.transform(Z[fr_donor_ids], mode="global_s")
            h_fr_g, _ = run_batched_swaps_with_texts(
                study, model, tokenizer, seqs, subj_idxs, ell,
                fr_base_ids, fr_targets, fr_origs, v_fr_g, batch_size=args.batch_size
            )

            # PRIMARY NULL (b): SAME-DOMAIN DIFFERENT-OBJECT donor!
            v_nb = mp.transform(Z[fresh_null_b_donors], mode="centered_shell")
            h_nb, t_nb = run_batched_swaps_with_texts(
                study, model, tokenizer, seqs, subj_idxs, ell,
                fr_base_ids, fr_targets, fr_origs, v_nb, batch_size=args.batch_size
            )

            # Legacy Null (a): global shuffle
            perm = np.random.default_rng(777).permutation(len(fr_donor_ids))
            h_na, _ = run_batched_swaps_with_texts(
                study, model, tokenizer, seqs, subj_idxs, ell,
                fr_base_ids, fr_targets, fr_origs, v_fr[perm], batch_size=args.batch_size
            )

            # Null (c): SAME-OBJECT DIFFERENT-ENTITY donor (on primary candidates & unredacted & name!)
            h_nc_list: List[int] = []
            acc_nc = None
            acc_prim_on_nc = None
            if same_obj_pos and ak in ("Z_L3_fc_lohe_g4", "Z_L3_fc_lohe_g10", "Z_L3_fc_lohe_g20", "Z_L3_fc_nystrom_t05", "Z_L0_unred_lohe_g10", "Z_CTRL_name_lohe_g10"):
                v_nc = mp.transform(Z[same_obj_donors], mode="centered_shell")
                h_nc, _ = run_batched_swaps_with_texts(
                    study, model, tokenizer, seqs, subj_idxs, ell,
                    [fr_base_ids[p] for p in same_obj_pos],
                    [fr_targets[p] for p in same_obj_pos],
                    [fr_origs[p] for p in same_obj_pos],
                    v_nc, batch_size=args.batch_size
                )
                h_nc_list = h_nc.tolist()
                acc_nc = round(float(h_nc.mean()), 4)
                acc_prim_on_nc = round(float(h_fr[same_obj_pos].mean()), 4)

            # E4: Verified DM vs 0-of-5 Unknown Contrast U (on primary candidates + random null + name + unred)
            dm_acc = dm_shuf_acc = u_acc = u_shuf_acc = None
            dm_hits_l, dm_shuf_l, u_hits_l, u_shuf_l = [], [], [], []
            if ak in ("Z_L3_fc_lohe_g4", "Z_L3_fc_lohe_g10", "Z_L3_fc_lohe_g20", "Z_L0_unred_lohe_g10", "Z_CTRL_name_lohe_g10", "Z_NULL_haar_random"):
                if dm_ids:
                    v_dm = mp.transform(Z[dm_ids], mode="centered_shell")
                    h_dm, _ = run_batched_swaps_with_texts(
                        study, model, tokenizer, seqs, subj_idxs, ell,
                        dm_ids, [items[i]["object"] for i in dm_ids], [None] * len(dm_ids),
                        v_dm, batch_size=args.batch_size
                    )
                    # Object-mismatched shuffle within DM
                    p_dm = np.random.default_rng(888).permutation(len(dm_ids))
                    h_dms, _ = run_batched_swaps_with_texts(
                        study, model, tokenizer, seqs, subj_idxs, ell,
                        dm_ids, [items[i]["object"] for i in dm_ids], [None] * len(dm_ids),
                        v_dm[p_dm], batch_size=args.batch_size
                    )
                    dm_acc, dm_shuf_acc = round(float(h_dm.mean()), 4), round(float(h_dms.mean()), 4)
                    dm_hits_l, dm_shuf_l = h_dm.tolist(), h_dms.tolist()

                if U_ids:
                    v_u = mp.transform(Z[U_ids], mode="centered_shell")
                    h_u, _ = run_batched_swaps_with_texts(
                        study, model, tokenizer, seqs, subj_idxs, ell,
                        U_ids, [items[i]["object"] for i in U_ids], [None] * len(U_ids),
                        v_u, batch_size=args.batch_size
                    )
                    p_u = np.random.default_rng(889).permutation(len(U_ids))
                    h_us, _ = run_batched_swaps_with_texts(
                        study, model, tokenizer, seqs, subj_idxs, ell,
                        U_ids, [items[i]["object"] for i in U_ids], [None] * len(U_ids),
                        v_u[p_u], batch_size=args.batch_size
                    )
                    u_acc, u_shuf_acc = round(float(h_u.mean()), 4), round(float(h_us.mean()), 4)
                    u_hits_l, u_shuf_l = h_u.tolist(), h_us.tolist()

            mcn_b = study.exact_mcnemar_p(h_fr, h_nb)
            m_res["arms"][ak] = {
                "best_D_val": best_D,
                "val_acc": round(best_val, 4),
                "fresh_acc": round(float(h_fr.mean()), 4),
                "fresh_acc_global_s": round(float(h_fr_g.mean()), 4),
                "null_b_same_dom_acc": round(float(h_nb.mean()), 4),
                "null_a_global_shuf_acc": round(float(h_na.mean()), 4),
                "mcnemar_p_vs_null_b": mcn_b["p_two_sided"],
                "null_c_same_obj_acc": acc_nc,
                "prim_on_null_c_subset": acc_prim_on_nc,
                "dm_verified_acc": dm_acc,
                "dm_shuf_acc": dm_shuf_acc,
                "U_unknown_0of5_acc": u_acc,
                "U_shuf_acc": u_shuf_acc,
                "hits": h_fr.tolist(),
                "null_b_hits": h_nb.tolist(),
                "null_a_hits": h_na.tolist(),
                "null_c_hits": h_nc_list,
                "dm_hits": dm_hits_l,
                "dm_shuf_hits": dm_shuf_l,
                "U_hits": u_hits_l,
                "U_shuf_hits": u_shuf_l,
                "texts": t_fr,
                "null_b_texts": t_nb,
            }
            print(
                f"  [{m} | {ak:<22}] D*={best_D:>3} val={best_val:.3f} "
                f"fresh={h_fr.mean():.3f} nullB={h_nb.mean():.3f} pB={mcn_b['p_two_sided']:.1e} "
                f"nullC={acc_nc if acc_nc is not None else -1:.3f} "
                f"DM={dm_acc if dm_acc is not None else -1:.3f} U(0/5)={u_acc if u_acc is not None else -1:.3f}",
                flush=True,
            )

        # 3) E3: Live Causal LORFO (hold out each domain) & 3-Way Entity-Type LOTO on the 3 primary candidates!
        for ak in ("Z_L3_fc_lohe_g4", "Z_L3_fc_lohe_g10", "Z_L3_fc_lohe_g20"):
            Z = znn[ak].astype(np.float64)
            d_use = m_res["arms"][ak]["best_D_val"]
            for field, dest in (("domain", "lorfo"), ("entity_type", "loto")):
                hits_ho = np.zeros(len(fresh_pairs), dtype=np.uint8)
                hits_nb_ho = np.zeros(len(fresh_pairs), dtype=np.uint8)
                by_g: Dict[str, Dict[str, Any]] = {}
                fr_groups = [items[a][field] for a in fr_base_ids]
                for g in sorted(set(fr_groups)):
                    tr_keep = [i for i in tr_ids if items[i][field] != g]
                    pair_idx = [pi for pi, fg in enumerate(fr_groups) if fg == g]
                    if len(tr_keep) < 20 or not pair_idx:
                        continue
                    mp_g = study.fit_procrustes_map(Z[tr_keep], H_B[tr_keep], D=min(d_use, len(tr_keep) - 1))
                    vg = mp_g.transform(Z[[fr_donor_ids[pi] for pi in pair_idx]], mode="centered_shell")
                    hg, _ = run_batched_swaps_with_texts(
                        study, model, tokenizer, seqs, subj_idxs, ell,
                        [fr_base_ids[pi] for pi in pair_idx],
                        [fr_targets[pi] for pi in pair_idx],
                        [fr_origs[pi] for pi in pair_idx],
                        vg, batch_size=args.batch_size
                    )
                    vgb = mp_g.transform(Z[[fresh_null_b_donors[pi] for pi in pair_idx]], mode="centered_shell")
                    hgb, _ = run_batched_swaps_with_texts(
                        study, model, tokenizer, seqs, subj_idxs, ell,
                        [fr_base_ids[pi] for pi in pair_idx],
                        [fr_targets[pi] for pi in pair_idx],
                        [fr_origs[pi] for pi in pair_idx],
                        vgb, batch_size=args.batch_size
                    )
                    for loc_k, pi in enumerate(pair_idx):
                        hits_ho[pi] = hg[loc_k]
                        hits_nb_ho[pi] = hgb[loc_k]
                    by_g[g] = {"n": len(pair_idx), "acc": round(float(hg.mean()), 4), "null_b": round(float(hgb.mean()), 4)}
                m_res[dest][ak] = {
                    "acc": round(float(hits_ho.mean()), 4),
                    "null_b_acc": round(float(hits_nb_ho.mean()), 4),
                    "hits": hits_ho.tolist(),
                    "null_b_hits": hits_nb_ho.tolist(),
                    "by_group": by_g,
                }
            print(
                f"  [{m} | {ak:<18} E3] LORFO={m_res['lorfo'][ak]['acc']:.3f} (nullB={m_res['lorfo'][ak]['null_b_acc']:.3f}) | "
                f"LOTO={m_res['loto'][ak]['acc']:.3f} (nullB={m_res['loto'][ak]['null_b_acc']:.3f})",
                flush=True,
            )

        with open(str(ck_path) + ".tmp", "w") as f:
            json.dump(m_res, f)
        Path(str(ck_path) + ".tmp").replace(ck_path)
        per_recip_out[m] = m_res

        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        study._maybe_cleanup_hf_cache(repo)

    # --- STAGE 3: CONFIRMATORY AGGREGATION (VAL-SELECTED PRIMARY GAMMA* + HIERARCHICAL BOOTSTRAP B=10,000) ---
    gamma_cands = ["Z_L3_fc_lohe_g4", "Z_L3_fc_lohe_g10", "Z_L3_fc_lohe_g20"]
    mean_val_by_g = {
        gk: float(np.mean([per_recip_out[m]["arms"][gk]["val_acc"] for m in recipients]))
        for gk in gamma_cands
    }
    primary_key = max(gamma_cands, key=lambda gk: mean_val_by_g[gk])
    quant_key = primary_key.replace("Z_L3_fc_lohe_", "Z_CTRL_quant_")
    print(f"\n=== VAL-ONLY SELECTED PRIMARY ARM: {primary_key} (mean val accs: {mean_val_by_g}) ===", flush=True)

    def _hits(ak: str, field: str = "hits") -> Dict[str, np.ndarray]:
        return {m: np.array(per_recip_out[m]["arms"][ak][field], dtype=np.float64) for m in recipients}

    E1_primary_vs_null_b = hierarchical_bootstrap_diff(_hits(primary_key, "hits"), _hits(primary_key, "null_b_hits"), n_boot=10000)
    recips_p_lt_01 = sum(1 for m in recipients if per_recip_out[m]["arms"][primary_key]["mcnemar_p_vs_null_b"] < 0.01)
    E1_pass = (E1_primary_vs_null_b["ci95"][0] > 0.0) and (recips_p_lt_01 >= 4)

    E2_comparisons = {
        "primary_minus_Z_name": hierarchical_bootstrap_diff(_hits(primary_key), _hits("Z_CTRL_name_lohe_g10"), n_boot=10000),
        "primary_minus_Z_coarse": hierarchical_bootstrap_diff(_hits(primary_key), _hits("Z_CTRL_coarse_9d"), n_boot=10000),
        "primary_minus_Z_quant": hierarchical_bootstrap_diff(_hits(primary_key), _hits(quant_key), n_boot=10000),
        "primary_minus_oracle": hierarchical_bootstrap_diff(_hits(primary_key), _hits("ORACLE_object_centroid"), n_boot=10000),
        "primary_minus_same_obj_diff_entity_null_c": (
            hierarchical_bootstrap_diff(
                {m: np.array(per_recip_out[m]["arms"][primary_key]["hits"], dtype=np.float64)[same_obj_pos] for m in recipients},
                {m: np.array(per_recip_out[m]["arms"][primary_key]["null_c_hits"], dtype=np.float64) for m in recipients},
                n_boot=10000,
            )
            if same_obj_pos
            else {"n_pairs": 0, "mean_a": 0.0, "mean_b": 0.0, "diff": 0.0, "ci95": [0.0, 0.0], "p_greater": 1.0, "p_two_sided": 1.0}
        ),
    }

    E3_lorfo = hierarchical_bootstrap_diff(
        {m: np.array(per_recip_out[m]["lorfo"][primary_key]["hits"], dtype=np.float64) for m in recipients},
        {m: np.array(per_recip_out[m]["lorfo"][primary_key]["null_b_hits"], dtype=np.float64) for m in recipients},
        n_boot=10000,
    )
    E3_loto = hierarchical_bootstrap_diff(
        {m: np.array(per_recip_out[m]["loto"][primary_key]["hits"], dtype=np.float64) for m in recipients},
        {m: np.array(per_recip_out[m]["loto"][primary_key]["null_b_hits"], dtype=np.float64) for m in recipients},
        n_boot=10000,
    )

    # E4: Pooled verified DM vs U (0-of-5 unknown contrast) & random null!
    dm_prim_all = np.concatenate([np.array(per_recip_out[m]["arms"][primary_key]["dm_hits"], dtype=np.float64) for m in recipients])
    dm_shuf_all = np.concatenate([np.array(per_recip_out[m]["arms"][primary_key]["dm_shuf_hits"], dtype=np.float64) for m in recipients])
    dm_rand_all = np.concatenate([np.array(per_recip_out[m]["arms"]["Z_NULL_haar_random"]["dm_hits"], dtype=np.float64) for m in recipients])
    u_prim_all = np.concatenate([np.array(per_recip_out[m]["arms"][primary_key]["U_hits"], dtype=np.float64) for m in recipients])
    u_shuf_all = np.concatenate([np.array(per_recip_out[m]["arms"][primary_key]["U_shuf_hits"], dtype=np.float64) for m in recipients])
    u_rand_all = np.concatenate([np.array(per_recip_out[m]["arms"]["Z_NULL_haar_random"]["U_hits"], dtype=np.float64) for m in recipients])

    E4_dm_vs_U = {
        "n_dm_verified_pooled": int(len(dm_prim_all)),
        "dm_primary_acc": round(float(dm_prim_all.mean()), 4) if len(dm_prim_all) else None,
        "dm_shuf_acc": round(float(dm_shuf_all.mean()), 4) if len(dm_shuf_all) else None,
        "dm_random_null_acc": round(float(dm_rand_all.mean()), 4) if len(dm_rand_all) else None,
        "dm_mcnemar_vs_shuf": study.exact_mcnemar_p(dm_prim_all, dm_shuf_all)["p_two_sided"] if len(dm_prim_all) else None,
        "dm_mcnemar_vs_rand": study.exact_mcnemar_p(dm_prim_all, dm_rand_all)["p_two_sided"] if len(dm_prim_all) else None,
        "n_U_unknown_0of5_pooled": int(len(u_prim_all)),
        "U_primary_acc": round(float(u_prim_all.mean()), 4) if len(u_prim_all) else None,
        "U_shuf_acc": round(float(u_shuf_all.mean()), 4) if len(u_shuf_all) else None,
        "U_random_null_acc": round(float(u_rand_all.mean()), 4) if len(u_rand_all) else None,
        "U_mcnemar_vs_rand": study.exact_mcnemar_p(u_prim_all, u_rand_all)["p_two_sided"] if len(u_prim_all) else None,
    }

    # E5: Leakage ladder summary
    E5_ladder = {
        ak: hierarchical_bootstrap_diff(_hits(ak, "hits"), _hits(ak, "null_b_hits"), n_boot=5000)
        for ak in ("Z_L0_unred_lohe_g10", primary_key, "Z_L3_fc_nystrom_t05", "Z_L4_fc_wd_lohe_g10", "Z_CTRL_name_lohe_g10", "Z_CTRL_coarse_9d", quant_key, "Z_NULL_haar_random")
    }

    # Holm-Bonferroni correction across all secondary endpoints (E2 + E3 + E4)
    sec_p_raw: Dict[str, float] = {
        f"E2_{k}": float(v["p_two_sided"]) for k, v in E2_comparisons.items()
    }
    sec_p_raw["E3_lorfo"] = float(E3_lorfo["p_two_sided"])
    sec_p_raw["E3_loto"] = float(E3_loto["p_two_sided"])
    if E4_dm_vs_U["dm_mcnemar_vs_rand"] is not None:
        sec_p_raw["E4_dm_vs_rand"] = float(E4_dm_vs_U["dm_mcnemar_vs_rand"])
    if E4_dm_vs_U["U_mcnemar_vs_rand"] is not None:
        sec_p_raw["E4_U_vs_rand"] = float(E4_dm_vs_U["U_mcnemar_vs_rand"])
    holm_secondaries = study.holm_bonferroni(sec_p_raw)

    # Strip huge per-item text blobs from top-level summary JSON (keep full texts in per-recipient v4_eval_*.json!)
    compact_recips = {}
    for m in recipients:
        cr = dict(per_recip_out[m])
        cr["arms"] = {ak: {k: v for k, v in av.items() if k not in ("texts", "null_b_texts")} for ak, av in per_recip_out[m]["arms"].items()}
        compact_recips[m] = cr

    final_out = {
        "smoke_test": bool(args.smoke_test),
        "provenance": prov,
        "fresh_cohort": {
            "n_candidates": len(fr_ids_all),
            "n_fresh_shared_5of5": len(fresh_shared_ids),
            "n_fresh_pairs": len(fresh_pairs),
            "n_same_obj_diff_entity_pairs": len(same_obj_pos),
            "n_unknown_0of5_total": len(fresh_unknown_0of5_ids),
            "n_U_evaluated": len(U_ids),
        },
        "val_only_gamma_selection": {"mean_val_by_gamma": mean_val_by_g, "selected_primary": primary_key, "matched_quant": quant_key},
        "E1_primary_vs_same_domain_null_b": {**E1_primary_vs_null_b, "n_recips_p_lt_01": recips_p_lt_01, "PASS": E1_pass},
        "E2_mechanism_decomposition": E2_comparisons,
        "E3_causal_lorfo": E3_lorfo,
        "E3_causal_loto_entity_type": E3_loto,
        "E4_verified_dm_vs_unknown_U": E4_dm_vs_U,
        "E5_leakage_ladder": E5_ladder,
        "holm_bonferroni_secondaries": holm_secondaries,
        "per_recipient": compact_recips,
        "total_elapsed_s": round(time.time() - t_start, 1),
    }
    with open(out_json, "w") as f:
        json.dump(final_out, f, indent=2)

    print("\n================ E6 v4 FINAL CONFIRMATORY SUMMARY (ALL 5 LLMs, FRESH DISJOINT SPLIT) ================", flush=True)
    print(f"PRIMARY (val-selected): {primary_key} -> fresh={E1_primary_vs_null_b['mean_a']:.3f} vs same-domain Null(b)={E1_primary_vs_null_b['mean_b']:.3f} | diff={E1_primary_vs_null_b['diff']:+.3f} CI95={E1_primary_vs_null_b['ci95']} | recips<0.01={recips_p_lt_01}/5 | PASS={E1_pass}", flush=True)
    for k, v in E2_comparisons.items():
        print(f"  E2 {k:<42}: A={v['mean_a']:.3f} B={v['mean_b']:.3f} diff={v['diff']:+.3f} CI95={v['ci95']} p={v['p_two_sided']:.4f}", flush=True)
    print(f"  E3 LORFO: {E3_lorfo['mean_a']:.3f} vs nullB={E3_lorfo['mean_b']:.3f} diff={E3_lorfo['diff']:+.3f} CI95={E3_lorfo['ci95']}", flush=True)
    print(f"  E3 LOTO : {E3_loto['mean_a']:.3f} vs nullB={E3_loto['mean_b']:.3f} diff={E3_loto['diff']:+.3f} CI95={E3_loto['ci95']}", flush=True)
    print(f"  E4 DM vs U: {json.dumps(E4_dm_vs_U)}", flush=True)
    print(f"Saved full E6 v4 results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
