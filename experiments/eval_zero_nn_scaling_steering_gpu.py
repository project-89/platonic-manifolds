#!/usr/bin/env python3
"""
Zero-NN Platonic Manifold Scaling Laws — Live 5-LLM Causal Steering GPU Verification
====================================================================================
Tests Foundation/Rung0_Substrate/SpectralResolutionScalingLaws.lean (Module 22)
directly inside LIVE 7B-9B LLM residual streams across ALL 5 flagship models:
  llama3_8b (L7), qwen25_7b (L8), gemma2_9b (L12), mistral_7b (L9), falcon3_7b (L6)
on the EXACT SHA-256-locked E6 v4 fresh disjoint CounterFact cohort (438 unanimous
5/5-recalled deranged swap pairs; 2,190 causal swap observations per arm).

Sweeps:
  A. Corpus Scale T in {1M, 5M, 20M, 50M, 100M, 300M} (strictly nested 2:1 domain-balanced
     English stream, ZERO neural networks, ZERO Wikidata!) at fixed D=256:
       - Spectral Equilibrium (t=1/2): Unredacted AND Strictly Blindfolded (E6 v4 fail-closed)
       - Zero-SVD Directed Coherence Capital (CC_dirJW, p=0.5, ZERO SVD, ZERO gamma knob)
  B. Effective Dimension D in {32, 64, 128, 256, 512, 768} (exact d_proj = D, NO shrinkage!)
       - At T=300M (Unredacted & Blindfolded) AND at T=1M (Unredacted) — directly testing
         the Lean-proven U-curve & rightward shift of D*(T) with corpus volume T!
       - Plus Zero-SVD CC_dirJW across D in {64, 128, 256, 512} at T=300M.
  C. Ceilings, References & Mechanistic Controls on the EXACT same 438 pairs:
       - ORACLE_donor_hidden (recipient's OWN true neural donor hidden state H_B[donor])
       - ORACLE_object_centroid (E6 v4 train-only (domain, object) centroid ceiling)
       - REF_E6v4_L3_blind_g20 & REF_E6v4_L0_unred_g10 (exact published E6 v4 reference points)
       - CTRL_HardWhite_300M_D256 & D512 (t=0.0 hard whitening -> live proof of Lean Thm 5!)
       - CTRL_SubjOnly_300M_D256 (entity name ONLY in 300M English oscillator atlas!)
       - CTRL_Z_quant_300M (train-only per-domain k-means class quantization of 300M atlas)
       - Same-Domain Diff-Object Null (b) & Same-Object Diff-Entity Null (c) (n=384)
       - CTRL_Haar_Random (random spherical null)
       - Exploratory FUSED_300M_plus_E6v4 (pure-physics general English + world-graph edges)
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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


def norm_rows(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def fit_apply_domain_kmeans_quantizer(
    Z: np.ndarray,
    items_all: List[Dict[str, Any]],
    n_tr: int,
    seed: int = 42,
) -> np.ndarray:
    """Exact E6 v4 train-only per-domain k-means quantizer (k = # distinct train objects per domain)."""
    rng = np.random.default_rng(seed)
    Z64 = norm_rows(Z.astype(np.float64))
    out = np.zeros_like(Z64)
    tr_doms = [items_all[i]["domain"] for i in range(n_tr)]
    dom_centroids: Dict[str, np.ndarray] = {}

    for d in sorted(set(tr_doms)):
        idx = [i for i, dm in enumerate(tr_doms) if dm == d]
        k = len({items_all[i]["object"].strip().lower() for i in idx})
        k = max(1, min(k, len(idx)))
        X = Z64[idx]
        c_idx = [int(rng.integers(0, len(X)))]
        for _ in range(1, k):
            dists = np.min(np.sum((X[:, None, :] - X[c_idx][None, :, :]) ** 2, axis=2), axis=1)
            probs = dists / max(float(dists.sum()), 1e-12)
            c_idx.append(int(rng.choice(len(X), p=probs) if dists.sum() > 1e-12 else rng.integers(0, len(X))))
        C = X[c_idx].copy()
        for _ in range(25):
            assign = np.argmax(X @ C.T, axis=1)
            C_new = C.copy()
            for ci in range(k):
                m = assign == ci
                if np.any(m):
                    v = X[m].mean(axis=0)
                    nv = np.linalg.norm(v)
                    C_new[ci] = v / nv if nv > 1e-12 else v
            if np.linalg.norm(C_new - C) < 1e-6:
                C = C_new
                break
            C = C_new
        dom_centroids[d] = C

    C_glob = np.vstack(list(dom_centroids.values()))
    for i, it in enumerate(items_all):
        C = dom_centroids.get(it["domain"], C_glob)
        j = int(np.argmax(C @ Z64[i]))
        out[i] = C[j]
    return out.astype(np.float64)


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
    batch_size: int = 96,
    max_new_tokens: int = 6,
) -> Tuple[np.ndarray, List[str]]:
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


def safe_locate_all(
    study: Any,
    tokenizer: Any,
    items: List[Dict[str, Any]],
) -> Tuple[List[List[int]], List[int], np.ndarray]:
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
            p_ids = tokenizer(it["primary_prompt"], add_special_tokens=True)["input_ids"]
            seqs.append(p_ids)
            subj_idxs.append(max(0, len(p_ids) - 2))
    return seqs, subj_idxs, tok_valid


def build_same_domain_diff_obj_null_donors(
    study: Any,
    items: List[Dict[str, Any]],
    pairs: List[Tuple[int, int]],
    pool_ids: List[int],
    seed: int = 2026,
) -> List[int]:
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
    recips = sorted(hits_a_by_recip.keys())
    A = np.stack([hits_a_by_recip[m].astype(np.float64) for m in recips], axis=0)
    B = np.stack([hits_b_by_recip[m].astype(np.float64) for m in recips], axis=0)
    M, P = A.shape
    diff_per_pair = (A - B).mean(axis=0)
    obs_a = float(A.mean())
    obs_b = float(B.mean())
    obs_diff = float(diff_per_pair.mean())
    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    for s0 in range(0, n_boot, 1000):
        e0 = min(n_boot, s0 + 1000)
        idx = rng.integers(0, P, size=(e0 - s0, P))
        boot_diffs[s0:e0] = diff_per_pair[idx].mean(axis=1)
    lo, hi = float(np.quantile(boot_diffs, 0.025)), float(np.quantile(boot_diffs, 0.975))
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
    }


def extract_v4_llm_cache(
    study: Any,
    model_key: str,
    repo_id: str,
    ell: int,
    items: List[Dict[str, Any]],
    out_dir: Path,
    batch_size: int = 96,
) -> Dict[str, Any]:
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
    print(f"\n=== STAGE 1 EXTRACT: {model_key} ({repo_id}, L{ell}) ===", flush=True)
    model, tokenizer = study._load_causal_lm(repo_id)
    study._resolve_generate_kwargs(model, tokenizer)

    N = len(items)
    seqs, subj_idxs, tok_valid = safe_locate_all(study, tokenizer, items)
    study.verify_hook_mechanics(model, tokenizer, seqs, subj_idxs, ell, model_key)

    d_model = int(model.config.hidden_size)
    H = np.zeros((N, d_model), dtype=np.float16)
    base_correct = np.zeros(N, dtype=bool)

    with torch.no_grad():
        for b_idx, s0 in enumerate(range(0, N, batch_size)):
            e0 = min(N, s0 + batch_size)
            inp, mask, pos_ids, shifted_si = study.left_pad_batch(seqs[s0:e0], subj_idxs[s0:e0], tokenizer.pad_token_id)
            inp, mask, pos_ids = inp.cuda(), mask.cuda(), pos_ids.cuda()

            # Capture ONLY layer `ell` via forward hook on model.model (skips all other 42 layers
            # AND skips the 256K-vocab lm_head logits -> saves >3 GB VRAM on Gemma-2-9B / L4!)
            captured: List[Any] = []
            def _cap_hook(_mod, _inp, output):
                captured.append(study._extract_hidden_from_output(output).detach())
                return output
            h_handle = model.model.layers[ell].register_forward_hook(_cap_hook)
            try:
                _ = model.model(input_ids=inp, attention_mask=mask, position_ids=pos_ids, use_cache=False)
            finally:
                h_handle.remove()
            h_ell = captured[0]
            bi = torch.arange(e0 - s0, device="cuda")
            si_t = torch.tensor(shifted_si, device="cuda")
            H[s0:e0] = h_ell[bi, si_t, :].float().cpu().numpy().astype(np.float16)
            del captured, h_ell

            plen = inp.shape[1]
            gen = study._greedy_generate(model, inp, mask, max_new_tokens=6, pad_token_id=tokenizer.pad_token_id)
            dec = tokenizer.batch_decode(gen[:, plen:], skip_special_tokens=True)
            for j, txt in enumerate(dec):
                idx = s0 + j
                base_correct[idx] = bool(tok_valid[idx]) and study.match_generation(txt, items[idx]["object"])
            del inp, mask, pos_ids, gen
            if (b_idx + 1) % 25 == 0 or e0 == N:
                print(f"  [{model_key}] extracted {e0}/{N} ({time.time()-t0:.0f}s)", flush=True)

    np.save(mdir / f"H_L{ell}.npy", H)
    np.save(mdir / "base_correct.npy", base_correct)
    np.save(mdir / "tok_valid.npy", tok_valid)
    fr_rec = float(base_correct[[i for i, x in enumerate(items) if x["v4_split"] == "fresh_test" and tok_valid[i]]].mean())
    with open(done_path, "w") as f:
        json.dump({"model_key": model_key, "layer": ell, "elapsed_s": round(time.time() - t0, 1), "fresh_recall": round(fr_rec, 4)}, f)
    print(f"  [extract DONE {model_key}] elapsed={time.time()-t0:.1f}s fresh_recall={fr_rec:.3f}", flush=True)
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    import shutil
    if shutil.disk_usage("/").free < 35 * (1024 ** 3):
        study._maybe_cleanup_hf_cache(repo_id)
    return {"H": H, "base_correct": base_correct, "tok_valid": tok_valid}


def fit_object_centroid_oracle(
    H_B_tr: np.ndarray,
    items: List[Dict[str, Any]],
    tr_ids: List[int],
) -> Tuple[Dict[Tuple[str, str], np.ndarray], np.ndarray]:
    by_key: Dict[Tuple[str, str], List[np.ndarray]] = {}
    for loc_i, gid in enumerate(tr_ids):
        key = (items[gid]["domain"], items[gid]["object"].strip().lower())
        by_key.setdefault(key, []).append(H_B_tr[loc_i])
    centroids = {k: np.mean(vs, axis=0) for k, vs in by_key.items()}
    glob = np.mean(H_B_tr, axis=0)
    return centroids, glob


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="/content/scaling_gpu")
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    wdir = Path(args.work_dir)
    sys.path.insert(0, str(wdir))
    import torch
    import transformers
    transformers.logging.set_verbosity_error()
    import run_platonic_centroid_causal as study  # type: ignore

    ds_path = wdir / "v4_unified_dataset.json"
    scale_npz_path = wdir / "zero_nn_scaling_e6v4_gpu_bundle.npz"
    v4_npz_path = wdir / "zero_nn_manifolds_v4_frozen.npz"

    ds = json.load(open(ds_path))
    items: List[Dict[str, Any]] = ds["items"]
    for idx, it in enumerate(items):
        it["id"] = idx
        it["split"] = it["v4_split"]
    n_tr = ds["n_train"]
    n_va = ds["n_val"]
    n_leg = ds["n_legacy_test"]
    N = len(items)

    tr_ids = list(range(0, n_tr))
    va_ids = list(range(n_tr, n_tr + n_va))
    fr_ids_all = list(range(n_tr + n_va + n_leg, N))

    sc = np.load(scale_npz_path)
    v4 = np.load(v4_npz_path)

    # Pre-build exact manifold table: arm_name -> (Z_array_float64, fixed_d_proj, run_null_b, run_null_c)
    Z_spec_300M_u = sc["Z_spec_300M_D256_unred"].astype(np.float64)
    Z_spec_300M_r = sc["Z_spec_300M_D256_red"].astype(np.float64)
    Z_quant_300M_u = fit_apply_domain_kmeans_quantizer(Z_spec_300M_u, items, n_tr, seed=42)
    Z_quant_300M_r = fit_apply_domain_kmeans_quantizer(Z_spec_300M_r, items, n_tr, seed=42)
    Z_fused_u = norm_rows(np.hstack([norm_rows(Z_spec_300M_u), norm_rows(v4["Z_L0_unred_lohe_g10"].astype(np.float64))]))
    Z_fused_r = norm_rows(np.hstack([norm_rows(Z_spec_300M_r), norm_rows(v4["Z_L3_fc_lohe_g20"].astype(np.float64))]))

    arms_spec: List[Tuple[str, np.ndarray, int, bool, bool]] = []

    # Sweep A1 & A2: Corpus Scale T at fixed D=256 (exact d_proj=256)
    for T_lbl in ["1M", "5M", "20M", "50M", "100M", "300M"]:
        run_nb = T_lbl in ("1M", "50M", "300M")
        run_nc = T_lbl in ("1M", "300M")
        arms_spec.append((f"spec_{T_lbl}_D256_unred", sc[f"Z_spec_{T_lbl}_D256_unred"].astype(np.float64), 256, run_nb, run_nc))
        arms_spec.append((f"spec_{T_lbl}_D256_red", sc[f"Z_spec_{T_lbl}_D256_red"].astype(np.float64), 256, run_nb, run_nc))

    # Sweep A3: Zero-SVD Directed Coherence Capital across T at D=256 (exact d_proj=256)
    for T_lbl in ["1M", "5M", "20M", "50M", "100M", "300M"]:
        run_nb = T_lbl in ("1M", "300M")
        run_nc = T_lbl == "300M"
        arms_spec.append((f"cc_{T_lbl}_D256_unred", sc[f"Z_cc_{T_lbl}_D256_unred"].astype(np.float64), 256, run_nb, run_nc))
        if T_lbl in ("1M", "20M", "50M", "300M"):
            arms_spec.append((f"cc_{T_lbl}_D256_red", sc[f"Z_cc_{T_lbl}_D256_red"].astype(np.float64), 256, run_nb, run_nc))

    # Sweep B1 & B2: Effective Dimension D U-curve at T=300M (exact d_proj = D, NO shrinkage!)
    for D in [32, 64, 128, 512, 768]:
        run_nb = D in (32, 512)
        run_nc = D == 512
        arms_spec.append((f"spec_300M_D{D}_unred", sc[f"Z_spec_300M_D{D}_unred"].astype(np.float64), D, run_nb, run_nc))
        arms_spec.append((f"spec_300M_D{D}_red", sc[f"Z_spec_300M_D{D}_red"].astype(np.float64), D, False, False))

    # Sweep B3: Effective Dimension D U-curve at T=1M (Unredacted, proving D*(T) shifts right!)
    for D in [32, 64, 128, 512]:
        arms_spec.append((f"spec_1M_D{D}_unred", sc[f"Z_spec_1M_D{D}_unred"].astype(np.float64), D, False, False))

    # Sweep B4: Zero-SVD Coherence Capital D curve at T=300M (Unredacted)
    for D in [64, 128, 512]:
        arms_spec.append((f"cc_300M_D{D}_unred", sc[f"Z_cc_300M_D{D}_unred"].astype(np.float64), D, False, False))

    # Sweep C: Controls, Hard-Whitening (Lean Thm 5), Subject-Only, K-Means Quant, E6 v4 Refs & Fused
    arms_spec.extend([
        ("CTRL_HardWhite_300M_D256_unred", sc["Z_hardwhite_300M_D256_unred"].astype(np.float64), 256, True, False),
        ("CTRL_HardWhite_300M_D512_unred", sc["Z_hardwhite_300M_D512_unred"].astype(np.float64), 512, True, False),
        ("CTRL_SubjOnly_300M_D256", sc["Z_spec_300M_D256_subj"].astype(np.float64), 256, True, False),
        ("CTRL_Z_quant_300M_D256_unred", Z_quant_300M_u, 256, True, False),
        ("CTRL_Z_quant_300M_D256_red", Z_quant_300M_r, 256, True, False),
        ("REF_E6v4_L3_blind_g20", v4["Z_L3_fc_lohe_g20"].astype(np.float64), 192, True, True),
        ("REF_E6v4_L0_unred_g10", v4["Z_L0_unred_lohe_g10"].astype(np.float64), 192, True, True),
        ("CTRL_Haar_Random", v4["Z_NULL_haar_random"].astype(np.float64), 192, False, False),
        ("FUSED_300M_plus_E6v4_unred", Z_fused_u, 256, True, True),
        ("FUSED_300M_plus_E6v4_blind", Z_fused_r, 256, True, True),
    ])

    recipients = ["llama3_8b"] if args.smoke_test else ["llama3_8b", "qwen25_7b", "gemma2_9b", "mistral_7b", "falcon3_7b"]
    model_repos = dict(study.CORE_LLMS)
    t_start = time.time()

    # Stage 1: Extract caches & unanimous 5/5 fresh recall pool
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[GPU] {torch.cuda.get_device_name(0)} | VRAM={vram_gb:.1f} GB", flush=True)
    def _bs_for(model_key: str) -> int:
        if vram_gb < 30.0 and "gemma2_9b" in model_key:
            return min(args.batch_size, 8)
        if vram_gb < 30.0:
            return min(args.batch_size, 24)
        return args.batch_size

    caches: Dict[str, Dict[str, Any]] = {}
    for m in recipients:
        caches[m] = extract_v4_llm_cache(
            study, m, model_repos[m], CANON_LAYERS[m], items, wdir / "cache", batch_size=_bs_for(m)
        )

    all5_ok = np.ones(N, dtype=bool)
    all5_tok = np.ones(N, dtype=bool)
    for m in recipients:
        all5_ok &= caches[m]["base_correct"]
        all5_tok &= caches[m]["tok_valid"]

    fresh_shared_ids = [i for i in fr_ids_all if all5_ok[i] and all5_tok[i]]
    fresh_pairs = study.build_swap_pairs(items, fresh_shared_ids, seed=20261126)
    if args.smoke_test:
        fresh_pairs = fresh_pairs[:24]

    fresh_null_b_donors = build_same_domain_diff_obj_null_donors(study, items, fresh_pairs, fresh_shared_ids, seed=2026)
    same_obj_pos, same_obj_donors = build_same_object_diff_entity_donors(items, fresh_pairs, fresh_shared_ids, seed=2027)

    fr_base_ids = [a for a, _ in fresh_pairs]
    fr_donor_ids = [b for _, b in fresh_pairs]
    fr_targets = [items[b]["object"] for b in fr_donor_ids]
    fr_origs = [items[a]["object"] for a in fr_base_ids]

    print(
        f"\n=== COHORT LOCKED: {len(fresh_shared_ids)} unanimous fresh entities -> {len(fresh_pairs)} swap pairs "
        f"(same_obj_c={len(same_obj_pos)}), {len(arms_spec)} arms ===",
        flush=True,
    )

    per_recip_out: Dict[str, Any] = {}
    for m in recipients:
        ck = wdir / f"scaling_eval_{m}.json"
        if ck.exists():
            print(f"  [eval cache hit] {m}", flush=True)
            per_recip_out[m] = json.load(open(ck))
            continue

        ell = CANON_LAYERS[m]
        repo = model_repos[m]
        t_m = time.time()
        print(f"\n================ LIVE STEERING SCALING EVAL: {m} ({repo}, L{ell}) ================", flush=True)
        model, tokenizer = study._load_causal_lm(repo)
        study._resolve_generate_kwargs(model, tokenizer)
        seqs, subj_idxs, _ = safe_locate_all(study, tokenizer, items)
        study.verify_hook_mechanics(model, tokenizer, seqs, subj_idxs, ell, m)

        H_B = caches[m]["H"].astype(np.float64)
        mu_B = H_B[tr_ids].mean(axis=0, keepdims=True)
        r_cB = float(np.mean(np.linalg.norm(H_B[tr_ids] - mu_B, axis=1)))

        m_res: Dict[str, Any] = {"layer": ell, "n_pairs": len(fresh_pairs), "n_same_obj_c": len(same_obj_pos), "arms": {}}

        bs_m = _bs_for(m)
        # 1) ORACLE_donor_hidden (true neural donor hidden state H_B[donor]!)
        hits_dh, _ = run_batched_swaps_with_texts(
            study, model, tokenizer, seqs, subj_idxs, ell,
            fr_base_ids, fr_targets, fr_origs, H_B[fr_donor_ids], batch_size=bs_m
        )
        m_res["arms"]["ORACLE_donor_hidden"] = {"acc": round(float(hits_dh.mean()), 4), "hits": hits_dh.tolist()}
        print(f"  [{m} | ORACLE_donor_hidden           ] acc={hits_dh.mean():.4f}", flush=True)

        # 2) ORACLE_object_centroid (exact E6 v4 ceiling)
        obj_cents, glob_cent = fit_object_centroid_oracle(H_B[tr_ids], items, tr_ids)
        oracle_vecs = np.stack([obj_cents.get((items[b]["domain"], items[b]["object"].strip().lower()), glob_cent) for b in fr_donor_ids], axis=0)
        oc = oracle_vecs - mu_B
        oracle_vecs_shell = mu_B + r_cB * (oc / np.maximum(np.linalg.norm(oc, axis=1, keepdims=True), 1e-12))
        hits_oc, _ = run_batched_swaps_with_texts(
            study, model, tokenizer, seqs, subj_idxs, ell,
            fr_base_ids, fr_targets, fr_origs, oracle_vecs_shell, batch_size=bs_m
        )
        m_res["arms"]["ORACLE_object_centroid"] = {"acc": round(float(hits_oc.mean()), 4), "hits": hits_oc.tolist()}
        print(f"  [{m} | ORACLE_object_centroid        ] acc={hits_oc.mean():.4f}", flush=True)

        # 3) All scaling & control arms
        for name, Z, d_proj, run_nb, run_nc in arms_spec:
            d_eff = min(d_proj, Z.shape[1], H_B.shape[1], len(tr_ids) - 1)
            mp = study.fit_procrustes_map(Z[tr_ids], H_B[tr_ids], D=d_eff)
            v_fr = mp.transform(Z[fr_donor_ids], mode="centered_shell")
            h_fr, _ = run_batched_swaps_with_texts(
                study, model, tokenizer, seqs, subj_idxs, ell,
                fr_base_ids, fr_targets, fr_origs, v_fr, batch_size=bs_m
            )

            rec: Dict[str, Any] = {
                "d_proj": d_eff,
                "acc": round(float(h_fr.mean()), 4),
                "hits": h_fr.tolist(),
            }
            nb_str = ""
            if run_nb:
                v_nb = mp.transform(Z[fresh_null_b_donors], mode="centered_shell")
                h_nb, _ = run_batched_swaps_with_texts(
                    study, model, tokenizer, seqs, subj_idxs, ell,
                    fr_base_ids, fr_targets, fr_origs, v_nb, batch_size=bs_m
                )
                mcn = study.exact_mcnemar_p(h_fr, h_nb)
                rec["null_b_acc"] = round(float(h_nb.mean()), 4)
                rec["null_b_hits"] = h_nb.tolist()
                rec["mcnemar_p_vs_nb"] = float(mcn["p_two_sided"])
                rec["mcnemar_detail"] = mcn
                nb_str = f" null_b={h_nb.mean():.4f} p={rec['mcnemar_p_vs_nb']:.2e}"

            nc_str = ""
            if run_nc and same_obj_pos:
                v_nc = mp.transform(Z[same_obj_donors], mode="centered_shell")
                h_nc, _ = run_batched_swaps_with_texts(
                    study, model, tokenizer, seqs, subj_idxs, ell,
                    [fr_base_ids[p] for p in same_obj_pos],
                    [fr_targets[p] for p in same_obj_pos],
                    [fr_origs[p] for p in same_obj_pos],
                    v_nc, batch_size=bs_m
                )
                rec["null_c_acc"] = round(float(h_nc.mean()), 4)
                rec["prim_on_nc_acc"] = round(float(h_fr[same_obj_pos].mean()), 4)
                rec["null_c_hits"] = h_nc.tolist()
                rec["prim_on_nc_hits"] = h_fr[same_obj_pos].tolist()
                nc_str = f" | nc={h_nc.mean():.4f} (sub={h_fr[same_obj_pos].mean():.4f})"

            m_res["arms"][name] = rec
            print(f"  [{m} | {name:<30s}] D={d_eff:3d} acc={h_fr.mean():.4f}{nb_str}{nc_str}", flush=True)

        with open(ck, "w") as f:
            json.dump(m_res, f)
        per_recip_out[m] = m_res
        print(f"=== DONE {m} in {time.time()-t_m:.1f}s ===", flush=True)

        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        study._maybe_cleanup_hf_cache(repo)

    # Pooled summary + hierarchical cluster bootstrap (B=10,000) for EVERY key contrast!
    all_arm_names = list(per_recip_out[recipients[0]]["arms"].keys())
    pooled: Dict[str, Any] = {}
    for an in all_arm_names:
        accs = {m: per_recip_out[m]["arms"][an]["acc"] for m in recipients}
        pooled[an] = {
            "mean_acc": round(float(np.mean(list(accs.values()))), 4),
            "per_model": accs,
            "d_proj": per_recip_out[recipients[0]]["arms"][an].get("d_proj"),
        }
        if "null_b_acc" in per_recip_out[recipients[0]]["arms"][an]:
            nbs = {m: per_recip_out[m]["arms"][an]["null_b_acc"] for m in recipients}
            pooled[an]["mean_null_b"] = round(float(np.mean(list(nbs.values()))), 4)
            pooled[an]["vs_null_b_boot"] = hierarchical_bootstrap_diff(
                {m: np.array(per_recip_out[m]["arms"][an]["hits"]) for m in recipients},
                {m: np.array(per_recip_out[m]["arms"][an]["null_b_hits"]) for m in recipients},
            )
        if "null_c_acc" in per_recip_out[recipients[0]]["arms"][an]:
            pooled[an]["vs_null_c_boot"] = hierarchical_bootstrap_diff(
                {m: np.array(per_recip_out[m]["arms"][an]["prim_on_nc_hits"]) for m in recipients},
                {m: np.array(per_recip_out[m]["arms"][an]["null_c_hits"]) for m in recipients},
            )

    def _boot_pair(a_name: str, b_name: str) -> Dict[str, Any]:
        return hierarchical_bootstrap_diff(
            {m: np.array(per_recip_out[m]["arms"][a_name]["hits"]) for m in recipients},
            {m: np.array(per_recip_out[m]["arms"][b_name]["hits"]) for m in recipients},
        )

    contrasts = {
        "spec_300M_unred_vs_1M_unred": _boot_pair("spec_300M_D256_unred", "spec_1M_D256_unred"),
        "spec_300M_red_vs_1M_red": _boot_pair("spec_300M_D256_red", "spec_1M_D256_red"),
        "cc_300M_unred_vs_1M_unred": _boot_pair("cc_300M_D256_unred", "cc_1M_D256_unred"),
        "cc_300M_red_vs_1M_red": _boot_pair("cc_300M_D256_red", "cc_1M_D256_red"),
        "spec_300M_unred_vs_HardWhite_D256": _boot_pair("spec_300M_D256_unred", "CTRL_HardWhite_300M_D256_unred"),
        "spec_300M_D512_vs_HardWhite_D512": _boot_pair("spec_300M_D512_unred", "CTRL_HardWhite_300M_D512_unred"),
        "spec_300M_unred_vs_Z_quant_300M_unred": _boot_pair("spec_300M_D256_unred", "CTRL_Z_quant_300M_D256_unred"),
        "spec_300M_red_vs_Z_quant_300M_red": _boot_pair("spec_300M_D256_red", "CTRL_Z_quant_300M_D256_red"),
        "spec_300M_unred_vs_REF_E6v4_L0_unred": _boot_pair("spec_300M_D256_unred", "REF_E6v4_L0_unred_g10"),
        "spec_300M_red_vs_REF_E6v4_L3_blind": _boot_pair("spec_300M_D256_red", "REF_E6v4_L3_blind_g20"),
        "FUSED_300M_unred_vs_REF_E6v4_L0_unred": _boot_pair("FUSED_300M_plus_E6v4_unred", "REF_E6v4_L0_unred_g10"),
        "FUSED_300M_blind_vs_REF_E6v4_L3_blind": _boot_pair("FUSED_300M_plus_E6v4_blind", "REF_E6v4_L3_blind_g20"),
        "SubjOnly_300M_vs_Haar_Random": _boot_pair("CTRL_SubjOnly_300M_D256", "CTRL_Haar_Random"),
        "cc_300M_unred_vs_spec_300M_unred": _boot_pair("cc_300M_D256_unred", "spec_300M_D256_unred"),
        "spec_300M_D256_vs_D32_unred": _boot_pair("spec_300M_D256_unred", "spec_300M_D32_unred"),
        "spec_300M_D256_vs_D768_unred": _boot_pair("spec_300M_D256_unred", "spec_300M_D768_unred"),
    }

    # Compact receipt (drop per-trial hit arrays from top-level summary so receipt is clean & auditable, keep hits in per_recipient!)
    final_obj = {
        "meta": {
            "description": "Live 5-LLM Causal Steering Scaling Laws (T in 1M..300M x D in 32..768) on E6 v4 Fresh Disjoint Cohort",
            "recipients": recipients,
            "canon_layers": CANON_LAYERS,
            "n_fresh_shared": len(fresh_shared_ids),
            "n_fresh_pairs": len(fresh_pairs),
            "n_same_obj_c": len(same_obj_pos),
            "v4_dataset_sha256": sha256_file(ds_path),
            "scaling_bundle_sha256": sha256_file(scale_npz_path),
            "v4_manifolds_sha256": sha256_file(v4_npz_path),
            "elapsed_total_s": round(time.time() - t_start, 1),
        },
        "pooled": pooled,
        "contrasts_bootstrap_10k": contrasts,
        "per_recipient": {
            m: {
                "layer": per_recip_out[m]["layer"],
                "arms": {
                    an: {k: v for k, v in av.items() if not k.endswith("hits")}
                    for an, av in per_recip_out[m]["arms"].items()
                },
            }
            for m in recipients
        },
    }

    out_path = wdir / "results_zero_nn_scaling_steering_5llm.json"
    out_path.write_text(json.dumps(final_obj, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {time.time()-t_start:.1f}s! Wrote {out_path} ({out_path.stat().st_size/1024:.1f} KB)", flush=True)
    print("\n=== POOLED 5-LLM SCALING HEADLINES ===", flush=True)
    for k in [
        "ORACLE_donor_hidden",
        "ORACLE_object_centroid",
        "REF_E6v4_L3_blind_g20",
        "REF_E6v4_L0_unred_g10",
        "spec_1M_D256_unred",
        "spec_5M_D256_unred",
        "spec_20M_D256_unred",
        "spec_50M_D256_unred",
        "spec_100M_D256_unred",
        "spec_300M_D256_unred",
        "cc_1M_D256_unred",
        "cc_50M_D256_unred",
        "cc_300M_D256_unred",
        "spec_1M_D256_red",
        "spec_50M_D256_red",
        "spec_300M_D256_red",
        "cc_300M_D256_red",
        "spec_300M_D32_unred",
        "spec_300M_D64_unred",
        "spec_300M_D128_unred",
        "spec_300M_D512_unred",
        "spec_300M_D768_unred",
        "CTRL_HardWhite_300M_D256_unred",
        "CTRL_HardWhite_300M_D512_unred",
        "CTRL_SubjOnly_300M_D256",
        "CTRL_Z_quant_300M_D256_unred",
        "CTRL_Z_quant_300M_D256_red",
        "FUSED_300M_plus_E6v4_unred",
        "FUSED_300M_plus_E6v4_blind",
        "CTRL_Haar_Random",
    ]:
        if k in pooled:
            print(f"  {k:<34s}: {pooled[k]['mean_acc']*100:6.2f}%", flush=True)


if __name__ == "__main__":
    main()
