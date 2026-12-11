#!/usr/bin/env python3
"""
Neural Model-Size Ladder Against Fixed Zero-NN Platonic Manifolds (GPU Suite)
=============================================================================
Directly tests the two central open questions raised by adversarial review &
Wang, Hess, Cheung & Isola (Dec 2026) ("Debates of the Platonic Representation
Hypothesis"):
  Q1. Holding the Zero-NN Platonic Manifold FIXED (and locking Procrustes rank
      d_proj = 192 identically across ALL model widths to eliminate hidden-size
      confounds), do larger neural LLMs move systematically closer to the pure-
      physics manifold — and how does that curve compare on the EXACT SAME AXES
      to neural-to-neural convergence (OpenAI-3-large, Gemini-001, cross-family LLM)?
  Q2. In LIVE causal steering across a single tokenizer family (Qwen2.5 0.5B ->
      1.5B -> 3B -> 7B [-> 14B on >=40GB VRAM]), does injecting a FIXED Zero-NN
      Platonic Manifold steer larger recipients more cleanly (both raw accuracy
      and fraction of each model's own neural self-swap ceiling)?

Evaluated on TWO independent model families with strictly pre-specified layer
depth ell = floor(0.25 * n_layers) (zero layer cherry-picking!):
  - Family A (Pythia-deduped, identical Pile pretraining corpus, 100x span):
      70M (L1), 160M (L3), 410M (L6), 1B (L4), 2.8B (L8), 6.9B (L8)
  - Family B (Qwen2.5, frontier pretraining corpus, 15x-30x span):
      0.5B (L6), 1.5B (L7), 3B (L9), 7B (L7) [+ 14B (L12) if VRAM >= 40 GB]

Benchmarks:
  1. Cross-corpus 0%-Wikipedia 2,000-sentence scientific corpus (1,400 train /
     600 held-out test, corpus.jsonl): mean-pooled (+ last-token check) hidden
     states aligned at locked d_proj=192 (and 128/256 sensitivity checks) against
     Zero-NN (1M, 20M, 300M, 200M 0%-Wiki, 1B Multi-Domain, 1B Zero-SVD CC),
     OpenAI-3-large, Gemini-001, BGE-large, E5-large, Cross-Family LLM anchor,
     and Haar Random null.
  2. E6 v4 world entities (900 train / 388 held-out test, subject-last-token):
     aligned at locked d_proj=192 against Zero-NN (300M, 200M 0%-Wiki, 1B, 1B CC,
     E6 v4 L3 blind & L0 unred), Cross-Family LLM anchor, and Haar Random null.
  3. Live Causal Steering across Qwen2.5 (0.5B -> 7B/14B) on BOTH unanimous
     shared fresh swap pairs (zero item-difficulty confound!) AND per-model
     recalled swap pairs (normalized by ORACLE_donor_hidden self-swap ceiling!).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
from scipy.stats import binomtest, spearmanr

PYTHIA_MODELS: List[Tuple[str, str, float]] = [
    ("pythia_70m", "EleutherAI/pythia-70m-deduped", 70e6),
    ("pythia_160m", "EleutherAI/pythia-160m-deduped", 160e6),
    ("pythia_410m", "EleutherAI/pythia-410m-deduped", 410e6),
    ("pythia_1b", "EleutherAI/pythia-1b-deduped", 1.01e9),
    ("pythia_2p8b", "EleutherAI/pythia-2.8b-deduped", 2.78e9),
    ("pythia_6p9b", "EleutherAI/pythia-6.9b-deduped", 6.86e9),
]

QWEN_MODELS_BASE: List[Tuple[str, str, float]] = [
    ("qwen25_0p5b", "Qwen/Qwen2.5-0.5B", 0.49e9),
    ("qwen25_1p5b", "Qwen/Qwen2.5-1.5B", 1.54e9),
    ("qwen25_3b", "Qwen/Qwen2.5-3B", 3.09e9),
    ("qwen25_7b", "Qwen/Qwen2.5-7B", 7.62e9),
]
QWEN_14B_SPEC: Tuple[str, str, float] = ("qwen25_14b", "Qwen/Qwen2.5-14B", 14.77e9)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_rows(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def get_backbone_and_layers(model: Any) -> Tuple[Any, Any]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model, model.model.layers
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox, model.gpt_neox.layers
    raise RuntimeError(f"Unsupported model architecture for layer hooking: {type(model)}")


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.mean(axis=0, keepdims=True)
    num = float(np.sum((Xc.T @ Yc) ** 2))
    dx = float(np.sum((Xc.T @ Xc) ** 2))
    dy = float(np.sum((Yc.T @ Yc) ** 2))
    denom = math.sqrt(max(dx * dy, 1e-24))
    return float(num / denom)


def eval_procrustes_full(
    Z_tr: np.ndarray,
    Z_te: np.ndarray,
    H_tr: np.ndarray,
    H_te: np.ndarray,
    d_proj: int,
) -> Dict[str, Any]:
    z_mu = Z_tr.mean(axis=0, keepdims=True)
    h_mu = H_tr.mean(axis=0, keepdims=True)
    Ztr = norm_rows(Z_tr.astype(np.float64) - z_mu)
    Zte = norm_rows(Z_te.astype(np.float64) - z_mu)
    Htr = norm_rows(H_tr.astype(np.float64) - h_mu)
    Hte = norm_rows(H_te.astype(np.float64) - h_mu)

    d_p = min(d_proj, Ztr.shape[1], Htr.shape[1], Ztr.shape[0] - 1)
    if Ztr.shape[1] > d_p:
        _, _, Vtz = np.linalg.svd(Ztr, full_matrices=False)
        Ztr = norm_rows(Ztr @ Vtz[:d_p].T)
        Zte = norm_rows(Zte @ Vtz[:d_p].T)
    if Htr.shape[1] > d_p:
        _, _, Vth = np.linalg.svd(Htr, full_matrices=False)
        Htr = norm_rows(Htr @ Vth[:d_p].T)
        Hte = norm_rows(Hte @ Vth[:d_p].T)

    U, _, Vt = np.linalg.svd(Ztr.T @ Htr, full_matrices=False)
    R = U @ Vt
    Zte_rot = Zte @ R
    S = Zte_rot @ Hte.T
    diag = np.diag(S)
    n_te = len(Zte)
    rk = np.argsort(-S, axis=1)
    hit1 = (rk[:, 0] == np.arange(n_te)).astype(np.uint8)
    hit10 = np.array([1 if i in rk[i, :10] else 0 for i in range(n_te)], dtype=np.uint8)
    cka = linear_cka(Zte, Hte)
    return {
        "d_proj": int(d_p),
        "top1": round(float(hit1.mean() * 100.0), 2),
        "top10": round(float(hit10.mean() * 100.0), 2),
        "cos": round(float(diag.mean()), 4),
        "cka": round(cka, 4),
        "se_t1": round(float(hit1.std(ddof=1) * 100.0 / math.sqrt(n_te)), 2),
        "se_t10": round(float(hit10.std(ddof=1) * 100.0 / math.sqrt(n_te)), 2),
        "hit1": hit1,
        "hit10": hit10,
    }


def paired_boot_mcnemar(
    h_a: np.ndarray,
    h_b: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    a = np.asarray(h_a, dtype=np.float64)
    b = np.asarray(h_b, dtype=np.float64)
    diff = (a - b) * 100.0
    n = diff.size
    a_only = int(np.sum((a == 1) & (b == 0)))
    b_only = int(np.sum((a == 0) & (b == 1)))
    p_mcn = float(binomtest(a_only, a_only + b_only, 0.5).pvalue) if (a_only + b_only) > 0 else 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bd = diff[idx].mean(axis=1)
    lo, hi = float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))
    return {
        "a": round(float(a.mean() * 100.0), 2),
        "b": round(float(b.mean() * 100.0), 2),
        "diff_pp": round(float(diff.mean()), 2),
        "ci95_pp": [round(lo, 2), round(hi, 2)],
        "p_mcnemar": float(f"{p_mcn:.3e}"),
        "n_items": int(n),
    }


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


def extract_model_ladder_cache(
    study: Any,
    model_key: str,
    repo_id: str,
    n_params: float,
    s2k_texts: List[str],
    e6_items: List[Dict[str, Any]],
    fr_ids_all: List[int],
    out_dir: Path,
    *,
    do_fresh_recall: bool,
    batch_size: int = 64,
    cleanup_hf: bool = False,
) -> Dict[str, Any]:
    import torch

    mdir = out_dir / f"ladder_{model_key}"
    done_path = mdir / "DONE.json"
    if done_path.exists():
        meta = json.loads(done_path.read_text())
        print(f"  [cache hit] {model_key} (L{meta['layer']}/{meta['n_layers']}, d={meta['d_model']})", flush=True)
        out = {
            "meta": meta,
            "H_s2k_mean": np.load(mdir / "H_s2k_mean.npy"),
            "H_s2k_last": np.load(mdir / "H_s2k_last.npy"),
            "H_e6": np.load(mdir / "H_e6.npy"),
            "tok_valid": np.load(mdir / "tok_valid.npy").astype(bool),
        }
        if do_fresh_recall and (mdir / "base_correct.npy").exists():
            out["base_correct"] = np.load(mdir / "base_correct.npy").astype(bool)
        return out

    mdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"\n=== EXTRACT {model_key} ({repo_id}, {n_params/1e6:.0f}M) ===", flush=True)
    model, tokenizer = study._load_causal_lm(repo_id)
    backbone, layers = get_backbone_and_layers(model)
    n_layers = len(layers)
    ell = int(math.floor(0.25 * n_layers))
    d_model = int(model.config.hidden_size)
    print(f"  [arch] n_layers={n_layers}, locked_ell=floor(0.25*{n_layers})={ell}, d_model={d_model}", flush=True)

    # --- 1) Benchmark 1: 2,000 scientific sentences (mean-pooled & last-token) ---
    n_s2k = len(s2k_texts)
    s2k_ids = []
    for txt in s2k_texts:
        ids = tokenizer.encode(txt, add_special_tokens=False)[:192]
        if not ids:
            ids = [tokenizer.eos_token_id]
        s2k_ids.append(ids)

    H_s2k_mean = np.zeros((n_s2k, d_model), dtype=np.float16)
    H_s2k_last = np.zeros((n_s2k, d_model), dtype=np.float16)
    bs_s2k = max(8, batch_size // 2)
    with torch.no_grad():
        for s0 in range(0, n_s2k, bs_s2k):
            e0 = min(n_s2k, s0 + bs_s2k)
            dummy_si = [len(s) - 1 for s in s2k_ids[s0:e0]]
            inp, mask, pos_ids, _ = study.left_pad_batch(s2k_ids[s0:e0], dummy_si, tokenizer.pad_token_id)
            inp, mask, pos_ids = inp.cuda(), mask.cuda(), pos_ids.cuda()
            captured: List[Any] = []
            def _cap(_m, _i, output):
                captured.append(study._extract_hidden_from_output(output).detach())
                return output
            hh = layers[ell].register_forward_hook(_cap)
            try:
                _ = backbone(input_ids=inp, attention_mask=mask, position_ids=pos_ids, use_cache=False)
            finally:
                hh.remove()
            h_ell = captured[0].float()
            mf = mask.unsqueeze(-1).float()
            h_mean = (h_ell * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
            h_last = h_ell[:, -1, :]
            H_s2k_mean[s0:e0] = h_mean.cpu().numpy().astype(np.float16)
            H_s2k_last[s0:e0] = h_last.cpu().numpy().astype(np.float16)
            del captured, h_ell, h_mean, h_last, inp, mask, pos_ids
    print(f"  [{model_key}] S2K (2,000 sentences) extracted ({time.time()-t0:.1f}s)", flush=True)

    # --- 2) Benchmark 2: E6 v4 3,304 entities (subject-last-token) ---
    seqs, subj_idxs, tok_valid = safe_locate_all(study, tokenizer, e6_items)
    N_e6 = len(e6_items)
    H_e6 = np.zeros((N_e6, d_model), dtype=np.float16)
    with torch.no_grad():
        for s0 in range(0, N_e6, batch_size):
            e0 = min(N_e6, s0 + batch_size)
            inp, mask, pos_ids, shifted_si = study.left_pad_batch(seqs[s0:e0], subj_idxs[s0:e0], tokenizer.pad_token_id)
            inp, mask, pos_ids = inp.cuda(), mask.cuda(), pos_ids.cuda()
            captured = []
            def _cap2(_m, _i, output):
                captured.append(study._extract_hidden_from_output(output).detach())
                return output
            hh = layers[ell].register_forward_hook(_cap2)
            try:
                _ = backbone(input_ids=inp, attention_mask=mask, position_ids=pos_ids, use_cache=False)
            finally:
                hh.remove()
            h_ell = captured[0]
            bi = torch.arange(e0 - s0, device="cuda")
            si_t = torch.tensor(shifted_si, device="cuda")
            H_e6[s0:e0] = h_ell[bi, si_t, :].float().cpu().numpy().astype(np.float16)
            del captured, h_ell, inp, mask, pos_ids
    print(f"  [{model_key}] E6 v4 (3,304 entities) extracted ({time.time()-t0:.1f}s)", flush=True)

    # --- 3) Optional fresh_test greedy baseline recall (for Qwen2.5 steering cohort!) ---
    base_correct = np.zeros(N_e6, dtype=bool)
    fresh_recall = None
    if do_fresh_recall:
        n_fr = len(fr_ids_all)
        with torch.no_grad():
            for s0 in range(0, n_fr, batch_size):
                e0 = min(n_fr, s0 + batch_size)
                sub_ids = fr_ids_all[s0:e0]
                inp, mask, _, _ = study.left_pad_batch(
                    [seqs[i] for i in sub_ids], [subj_idxs[i] for i in sub_ids], tokenizer.pad_token_id
                )
                inp, mask = inp.cuda(), mask.cuda()
                plen = inp.shape[1]
                gen = study._greedy_generate(model, inp, mask, max_new_tokens=6, pad_token_id=tokenizer.pad_token_id)
                dec = tokenizer.batch_decode(gen[:, plen:], skip_special_tokens=True)
                for j, txt in enumerate(dec):
                    gid = sub_ids[j]
                    base_correct[gid] = bool(tok_valid[gid]) and study.match_generation(txt, e6_items[gid]["object"])
                del inp, mask, gen
        valid_fr = [i for i in fr_ids_all if tok_valid[i]]
        fresh_recall = round(float(base_correct[valid_fr].mean()), 4)
        print(f"  [{model_key}] fresh recall ({len(valid_fr)} valid): {fresh_recall*100:.2f}% ({time.time()-t0:.1f}s)", flush=True)
        np.save(mdir / "base_correct.npy", base_correct)

    np.save(mdir / "H_s2k_mean.npy", H_s2k_mean)
    np.save(mdir / "H_s2k_last.npy", H_s2k_last)
    np.save(mdir / "H_e6.npy", H_e6)
    np.save(mdir / "tok_valid.npy", tok_valid)
    meta = {
        "model_key": model_key,
        "repo_id": repo_id,
        "n_params": n_params,
        "n_layers": n_layers,
        "layer": ell,
        "d_model": d_model,
        "fresh_recall": fresh_recall,
        "elapsed_s": round(time.time() - t0, 1),
    }
    done_path.write_text(json.dumps(meta, indent=2))

    del model, tokenizer, backbone, layers
    gc.collect()
    torch.cuda.empty_cache()
    if cleanup_hf or shutil.disk_usage("/").free < 45 * (1024 ** 3):
        study._maybe_cleanup_hf_cache(repo_id)

    out: Dict[str, Any] = {
        "meta": meta,
        "H_s2k_mean": H_s2k_mean,
        "H_s2k_last": H_s2k_last,
        "H_e6": H_e6,
        "tok_valid": tok_valid,
    }
    if do_fresh_recall:
        out["base_correct"] = base_correct
    return out


def run_batched_swaps(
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
    batch_size: int = 64,
    max_new_tokens: int = 6,
) -> np.ndarray:
    import torch

    _, layers = get_backbone_and_layers(model)
    N = len(base_item_ids)
    hits = np.zeros(N, dtype=np.uint8)
    if N == 0:
        return hits
    vec_all = torch.tensor(mapped_vectors, dtype=torch.bfloat16)
    with torch.no_grad():
        for s0 in range(0, N, batch_size):
            e0 = min(N, s0 + batch_size)
            inp, mask, _, shifted_si = study.left_pad_batch(
                [seqs[i] for i in base_item_ids[s0:e0]],
                [subj_idxs[i] for i in base_item_ids[s0:e0]],
                tokenizer.pad_token_id,
            )
            inp, mask = inp.cuda(), mask.cuda()
            b_vecs = vec_all[s0:e0].cuda()
            B = e0 - s0
            plen = inp.shape[1]
            fired = [False]
            def _swap(_m, _i, output):
                h = study._extract_hidden_from_output(output)
                if (not fired[0]) and h.shape[1] == plen:
                    fired[0] = True
                    h2 = h.clone()
                    for bi in range(B):
                        h2[bi, shifted_si[bi], :] = b_vecs[bi]
                    return study._replace_hidden_in_output(output, h2)
                return output
            hh = layers[layer_idx].register_forward_hook(_swap)
            try:
                gen = study._greedy_generate(model, inp, mask, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id)
            finally:
                hh.remove()
            assert fired[0], f"Swap hook did not fire on batch [{s0}:{e0}] layer {layer_idx}"
            dec = tokenizer.batch_decode(gen[:, plen:], skip_special_tokens=True)
            for bi, text in enumerate(dec):
                idx = s0 + bi
                ok_new = study.match_generation(text, target_answers[idx])
                orig_a = orig_answers[idx]
                ok_not_orig = True if orig_a is None else (not study.match_generation(text, orig_a))
                if ok_new and ok_not_orig:
                    hits[idx] = 1
    return hits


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


def fit_object_centroid_oracle(
    H_B_tr: np.ndarray,
    items: List[Dict[str, Any]],
    tr_ids: List[int],
) -> Tuple[Dict[Tuple[str, str], np.ndarray], np.ndarray]:
    by_key: Dict[Tuple[str, str], List[np.ndarray]] = {}
    for loc_i, gid in enumerate(tr_ids):
        key = (items[gid]["domain"], items[gid]["object"].strip().lower())
        by_key.setdefault(key, []).append(H_B_tr[loc_i])
    return {k: np.mean(vs, axis=0) for k, vs in by_key.items()}, np.mean(H_B_tr, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="/content/ladder_gpu")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--skip-14b", action="store_true")
    args = ap.parse_args()

    wdir = Path(args.work_dir)
    sys.path.insert(0, str(wdir))
    import torch
    import transformers
    transformers.logging.set_verbosity_error()
    import run_platonic_centroid_causal as study  # type: ignore

    t_start = time.time()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[GPU] {gpu_name} | VRAM={vram_gb:.1f} GB", flush=True)

    qwen_models = list(QWEN_MODELS_BASE)
    if (not args.skip_14b) and vram_gb >= 40.0:
        qwen_models.append(QWEN_14B_SPEC)
        print("  [14B enabled] VRAM >= 40 GB -> including Qwen/Qwen2.5-14B!", flush=True)
    else:
        print(f"  [14B skipped] VRAM={vram_gb:.1f} GB (<40 GB) -> running Qwen2.5 0.5B..7B + Pythia 70M..6.9B", flush=True)

    ds_path = wdir / "v4_unified_dataset.json"
    corp_path = wdir / "corpus.jsonl"
    donors_path = wdir / "model_ladder_donors.npz"

    ds = json.loads(ds_path.read_text())
    e6_items: List[Dict[str, Any]] = ds["items"]
    for idx, it in enumerate(e6_items):
        it["id"] = idx
        it["split"] = it["v4_split"]
    n_tr = ds["n_train"]
    n_va = ds["n_val"]
    n_leg = ds["n_legacy_test"]
    N_e6 = len(e6_items)
    tr_ids = list(range(0, n_tr))
    leg_te_ids = list(range(n_tr + n_va, n_tr + n_va + n_leg))
    fr_ids_all = list(range(n_tr + n_va + n_leg, N_e6))

    s2k_rows = [json.loads(l) for l in corp_path.read_text().splitlines() if l.strip()]
    s2k_texts = [r["text"] for r in s2k_rows]

    donors = np.load(donors_path, allow_pickle=False)
    c_tr = donors["S2K_c_tr"].astype(np.int64)
    c_te = donors["S2K_c_te"].astype(np.int64)

    def _bs_for(n_params: float) -> int:
        if vram_gb < 30.0:
            if n_params >= 6e9:
                return min(args.batch_size, 24)
            return min(args.batch_size, 48)
        if n_params >= 12e9:
            return min(args.batch_size, 48)
        return args.batch_size

    # ==================== STAGE 1: EXTRACT ALL MODELS ====================
    caches: Dict[str, Dict[str, Any]] = {}
    for mkey, repo, npar in PYTHIA_MODELS:
        caches[mkey] = extract_model_ladder_cache(
            study, mkey, repo, npar, s2k_texts, e6_items, fr_ids_all, wdir / "cache",
            do_fresh_recall=False, batch_size=_bs_for(npar), cleanup_hf=(npar >= 2e9),
        )
    for mkey, repo, npar in qwen_models:
        caches[mkey] = extract_model_ladder_cache(
            study, mkey, repo, npar, s2k_texts, e6_items, fr_ids_all, wdir / "cache",
            do_fresh_recall=True, batch_size=_bs_for(npar), cleanup_hf=False,
        )

    # ==================== STAGE 2: STATIC ALIGNMENT (BENCHMARKS 1 & 2) ====================
    print("\n================ STAGE 2: STATIC ALIGNMENT LADDER (d_proj=192 LOCKED) ================", flush=True)

    s2k_donors: Dict[str, np.ndarray] = {
        "ZeroNN_1M_D768": donors["S2K_1M_D768"].astype(np.float64),
        "ZeroNN_20M_D768": donors["S2K_20M_D768"].astype(np.float64),
        "ZeroNN_300M_D768": donors["S2K_300M_D768"].astype(np.float64),
        "ZeroNN_200M_0pctWiki_D768": donors["S2K_200M_nonwiki_D768"].astype(np.float64),
        "ZeroNN_1B_D768": donors["S2K_1B_D768"].astype(np.float64),
        "ZeroNN_1B_CC_D512": donors["S2K_1B_CC_D512"].astype(np.float64),
        "NN_OpenAI_3_large": donors["S2K_OpenAI_3_large"].astype(np.float64),
        "NN_Gemini_001": donors["S2K_Gemini_001"].astype(np.float64),
        "NN_E5_large": donors["S2K_E5_large"].astype(np.float64),
        "NN_BGE_large": donors["S2K_BGE_large"].astype(np.float64),
        "CTRL_Haar_Random": donors["S2K_Haar_random"].astype(np.float64),
    }

    e6_donors: Dict[str, np.ndarray] = {
        "ZeroNN_300M_D768_unred": donors["E6_300M_D768_unred"].astype(np.float64),
        "ZeroNN_300M_D768_red": donors["E6_300M_D768_red"].astype(np.float64),
        "ZeroNN_300M_D256_subj": donors["E6_300M_D256_subj"].astype(np.float64),
        "ZeroNN_200M_0pctWiki_D768_unred": donors["E6_200M_nonwiki_D768_unred"].astype(np.float64),
        "ZeroNN_200M_0pctWiki_D768_red": donors["E6_200M_nonwiki_D768_red"].astype(np.float64),
        "ZeroNN_1B_D768_unred": donors["E6_1B_D768_unred"].astype(np.float64),
        "ZeroNN_1B_D768_red": donors["E6_1B_D768_red"].astype(np.float64),
        "ZeroNN_1B_D768_subj": donors["E6_1B_D768_subj"].astype(np.float64),
        "ZeroNN_1B_CC_D512_unred": donors["E6_1B_CC_D512_unred"].astype(np.float64),
        "ZeroNN_1B_CC_D512_red": donors["E6_1B_CC_D512_red"].astype(np.float64),
        "ZeroNN_E6v4_L3_fc_blind": donors["E6_L3_fc_lohe_g20"].astype(np.float64),
        "ZeroNN_E6v4_L0_unred": donors["E6_L0_unred_lohe_g10"].astype(np.float64),
        "CTRL_Haar_Random": donors["E6_Haar_random"].astype(np.float64),
    }

    all_models_ordered = PYTHIA_MODELS + qwen_models
    static_s2k: Dict[str, Any] = {}
    static_s2k_last: Dict[str, Any] = {}
    static_s2k_d128: Dict[str, Any] = {}
    static_s2k_d256: Dict[str, Any] = {}
    static_e6: Dict[str, Any] = {}
    s2k_hits: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
    e6_hits: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}

    for mkey, repo, npar in all_models_ordered:
        is_pythia = mkey.startswith("pythia_")
        x_anchor_key = "qwen25_7b" if is_pythia else "pythia_6p9b"

        Hm = caches[mkey]["H_s2k_mean"].astype(np.float64)
        Hl = caches[mkey]["H_s2k_last"].astype(np.float64)
        He = caches[mkey]["H_e6"].astype(np.float64)
        H_x_s2k = caches[x_anchor_key]["H_s2k_mean"].astype(np.float64)
        H_x_e6 = caches[x_anchor_key]["H_e6"].astype(np.float64)

        # S2K mean-pooled (primary d_proj=192)
        static_s2k[mkey] = {"meta": caches[mkey]["meta"], "cross_anchor": x_anchor_key, "donors": {}}
        s2k_hits[mkey] = {}
        for dname, Z in list(s2k_donors.items()) + [("NN_CrossFamily_Anchor", H_x_s2k)]:
            res = eval_procrustes_full(Z[c_tr], Z[c_te], Hm[c_tr], Hm[c_te], d_proj=192)
            s2k_hits[mkey][dname] = (res.pop("hit1"), res.pop("hit10"))
            static_s2k[mkey]["donors"][dname] = res

        # S2K last-token & d_proj=128/256 sensitivity on 4 key targets
        static_s2k_last[mkey] = {}
        static_s2k_d128[mkey] = {}
        static_s2k_d256[mkey] = {}
        for dname, Z in [
            ("ZeroNN_300M_D768", s2k_donors["ZeroNN_300M_D768"]),
            ("ZeroNN_1B_D768", s2k_donors["ZeroNN_1B_D768"]),
            ("NN_OpenAI_3_large", s2k_donors["NN_OpenAI_3_large"]),
            ("NN_CrossFamily_Anchor", H_x_s2k),
        ]:
            rl = eval_procrustes_full(Z[c_tr], Z[c_te], Hl[c_tr], Hl[c_te], d_proj=192)
            rl.pop("hit1"); rl.pop("hit10")
            static_s2k_last[mkey][dname] = rl
            r128 = eval_procrustes_full(Z[c_tr], Z[c_te], Hm[c_tr], Hm[c_te], d_proj=128)
            r128.pop("hit1"); r128.pop("hit10")
            static_s2k_d128[mkey][dname] = r128
            r256 = eval_procrustes_full(Z[c_tr], Z[c_te], Hm[c_tr], Hm[c_te], d_proj=256)
            r256.pop("hit1"); r256.pop("hit10")
            static_s2k_d256[mkey][dname] = r256

        # E6 v4 entities (primary d_proj=192)
        static_e6[mkey] = {"meta": caches[mkey]["meta"], "cross_anchor": x_anchor_key, "donors": {}}
        e6_hits[mkey] = {}
        for dname, Z in list(e6_donors.items()) + [("NN_CrossFamily_Anchor", H_x_e6)]:
            res = eval_procrustes_full(Z[tr_ids], Z[leg_te_ids], He[tr_ids], He[leg_te_ids], d_proj=192)
            e6_hits[mkey][dname] = (res.pop("hit1"), res.pop("hit10"))
            static_e6[mkey]["donors"][dname] = res

        s_z300 = static_s2k[mkey]["donors"]["ZeroNN_300M_D768"]
        s_z1b = static_s2k[mkey]["donors"]["ZeroNN_1B_D768"]
        s_oai = static_s2k[mkey]["donors"]["NN_OpenAI_3_large"]
        s_xf = static_s2k[mkey]["donors"]["NN_CrossFamily_Anchor"]
        e_z1b = static_e6[mkey]["donors"]["ZeroNN_1B_D768_unred"]
        e_z1br = static_e6[mkey]["donors"]["ZeroNN_1B_D768_red"]
        e_xf = static_e6[mkey]["donors"]["NN_CrossFamily_Anchor"]
        print(
            f"  [{mkey:12s} | L{caches[mkey]['meta']['layer']:2d} d={caches[mkey]['meta']['d_model']:4d}] "
            f"S2K(600): 300M={s_z300['top1']:5.1f}/{s_z300['top10']:5.1f}% 1B={s_z1b['top1']:5.1f}/{s_z1b['top10']:5.1f}% "
            f"OAI={s_oai['top1']:5.1f}/{s_oai['top10']:5.1f}% XF={s_xf['top1']:5.1f}/{s_xf['top10']:5.1f}% | "
            f"E6(388): 1B_U={e_z1b['top1']:4.1f}/{e_z1b['top10']:5.1f}% 1B_B={e_z1br['top1']:4.1f}/{e_z1br['top10']:5.1f}% "
            f"XF={e_xf['top1']:4.1f}/{e_xf['top10']:5.1f}%",
            flush=True,
        )

    # Paired contrasts & Spearman trends across parameter scale
    def _family_trends(fam_specs: List[Tuple[str, str, float]], table: Dict[str, Any], hits_tbl: Dict[str, Any], donor_keys: List[str]) -> Dict[str, Any]:
        keys = [x[0] for x in fam_specs]
        log_p = [math.log10(x[2]) for x in fam_specs]
        lo_k, hi_k = keys[0], keys[-1]
        out_f: Dict[str, Any] = {"smallest": lo_k, "largest": hi_k, "by_donor": {}}
        for dk in donor_keys:
            t1_seq = [table[k]["donors"][dk]["top1"] for k in keys]
            t10_seq = [table[k]["donors"][dk]["top10"] for k in keys]
            cka_seq = [table[k]["donors"][dk]["cka"] for k in keys]
            rho1 = float(spearmanr(log_p, t1_seq).statistic)
            rho10 = float(spearmanr(log_p, t10_seq).statistic)
            rho_cka = float(spearmanr(log_p, cka_seq).statistic)
            out_f["by_donor"][dk] = {
                "top1_seq": t1_seq,
                "top10_seq": t10_seq,
                "cka_seq": cka_seq,
                "spearman_top1": round(rho1, 3) if not math.isnan(rho1) else None,
                "spearman_top10": round(rho10, 3) if not math.isnan(rho10) else None,
                "spearman_cka": round(rho_cka, 3) if not math.isnan(rho_cka) else None,
                "hi_vs_lo_t1": paired_boot_mcnemar(hits_tbl[hi_k][dk][0], hits_tbl[lo_k][dk][0]),
                "hi_vs_lo_t10": paired_boot_mcnemar(hits_tbl[hi_k][dk][1], hits_tbl[lo_k][dk][1]),
            }
        return out_f

    s2k_dkeys = list(s2k_donors.keys()) + ["NN_CrossFamily_Anchor"]
    e6_dkeys = list(e6_donors.keys()) + ["NN_CrossFamily_Anchor"]
    static_trends = {
        "pythia_s2k": _family_trends(PYTHIA_MODELS, static_s2k, s2k_hits, s2k_dkeys),
        "qwen25_s2k": _family_trends(qwen_models, static_s2k, s2k_hits, s2k_dkeys),
        "pythia_e6": _family_trends(PYTHIA_MODELS, static_e6, e6_hits, e6_dkeys),
        "qwen25_e6": _family_trends(qwen_models, static_e6, e6_hits, e6_dkeys),
    }

    # ==================== STAGE 3: LIVE CAUSAL STEERING LADDER (QWEN2.5) ====================
    print("\n================ STAGE 3: LIVE CAUSAL STEERING LADDER (QWEN2.5, d_proj=192 LOCKED) ================", flush=True)

    q_keys = [x[0] for x in qwen_models]
    # Unanimous shared cohort across ALL Qwen2.5 sizes (0.5B .. 7B/14B)
    unam_all = np.ones(N_e6, dtype=bool)
    for qk in q_keys:
        unam_all &= caches[qk]["base_correct"] & caches[qk]["tok_valid"]
    shared_all_ids = [i for i in fr_ids_all if unam_all[i]]
    shared_all_pairs = study.build_swap_pairs(e6_items, shared_all_ids, seed=20261210)
    shared_null_b = build_same_domain_diff_obj_null_donors(study, e6_items, shared_all_pairs, shared_all_ids, seed=2026)

    # Also unanimous cohort across 1.5B..7B/14B (larger n if 0.5B recall is modest!)
    q_keys_ge1p5 = [x[0] for x in qwen_models if x[0] != "qwen25_0p5b"]
    unam_1p5 = np.ones(N_e6, dtype=bool)
    for qk in q_keys_ge1p5:
        unam_1p5 &= caches[qk]["base_correct"] & caches[qk]["tok_valid"]
    shared_1p5_ids = [i for i in fr_ids_all if unam_1p5[i]]
    shared_1p5_pairs = study.build_swap_pairs(e6_items, shared_1p5_ids, seed=20261211)
    shared_1p5_null_b = build_same_domain_diff_obj_null_donors(study, e6_items, shared_1p5_pairs, shared_1p5_ids, seed=2027)

    print(
        f"  [Unanimous Cohorts] ALL Qwen2.5 ({len(q_keys)} sizes): {len(shared_all_ids)} entities -> {len(shared_all_pairs)} pairs | "
        f"Qwen2.5>=1.5B ({len(q_keys_ge1p5)} sizes): {len(shared_1p5_ids)} entities -> {len(shared_1p5_pairs)} pairs",
        flush=True,
    )

    steer_arms: List[Tuple[str, np.ndarray, bool]] = [
        ("ZeroNN_300M_D768_unred", e6_donors["ZeroNN_300M_D768_unred"], True),
        ("ZeroNN_300M_D768_red", e6_donors["ZeroNN_300M_D768_red"], True),
        ("ZeroNN_200M_0pctWiki_D768_unred", e6_donors["ZeroNN_200M_0pctWiki_D768_unred"], True),
        ("ZeroNN_1B_D768_unred", e6_donors["ZeroNN_1B_D768_unred"], True),
        ("ZeroNN_1B_D768_red", e6_donors["ZeroNN_1B_D768_red"], True),
        ("ZeroNN_1B_CC_D512_unred", e6_donors["ZeroNN_1B_CC_D512_unred"], False),
        ("ZeroNN_E6v4_L3_fc_blind", e6_donors["ZeroNN_E6v4_L3_fc_blind"], True),
        ("CTRL_Haar_Random", e6_donors["CTRL_Haar_Random"], False),
    ]

    steer_results: Dict[str, Any] = {
        "n_unanimous_all_pairs": len(shared_all_pairs),
        "n_unanimous_ge1p5_pairs": len(shared_1p5_pairs),
        "d_proj_locked": 192,
        "by_model": {},
    }
    unam_hits_by_model: Dict[str, Dict[str, np.ndarray]] = {}
    unam1p5_hits_by_model: Dict[str, Dict[str, np.ndarray]] = {}

    def _eval_cohort(
        model: Any,
        tokenizer: Any,
        seqs: List[List[int]],
        subj_idxs: List[int],
        ell: int,
        H_B: np.ndarray,
        mu_B: np.ndarray,
        r_cB: float,
        pairs: List[Tuple[int, int]],
        null_b_donors: List[int],
        bs_m: int,
        tag: str,
        mkey: str,
    ) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
        b_ids = [a for a, _ in pairs]
        d_ids = [b for _, b in pairs]
        targs = [e6_items[b]["object"] for b in d_ids]
        origs = [e6_items[a]["object"] for a in b_ids]
        out_c: Dict[str, Any] = {}
        hits_c: Dict[str, np.ndarray] = {}

        # ORACLE_donor_hidden
        h_dh = run_batched_swaps(study, model, tokenizer, seqs, subj_idxs, ell, b_ids, targs, origs, H_B[d_ids], batch_size=bs_m)
        oracle_dh = float(h_dh.mean())
        out_c["ORACLE_donor_hidden"] = {"acc": round(oracle_dh * 100.0, 2), "n_pairs": len(pairs)}
        hits_c["ORACLE_donor_hidden"] = h_dh

        # ORACLE_object_centroid
        oc_map, oc_glob = fit_object_centroid_oracle(H_B[tr_ids], e6_items, tr_ids)
        oc_raw = np.stack([oc_map.get((e6_items[b]["domain"], e6_items[b]["object"].strip().lower()), oc_glob) for b in d_ids], axis=0)
        oc_c = oc_raw - mu_B
        oc_shell = mu_B + r_cB * (oc_c / np.maximum(np.linalg.norm(oc_c, axis=1, keepdims=True), 1e-12))
        h_oc = run_batched_swaps(study, model, tokenizer, seqs, subj_idxs, ell, b_ids, targs, origs, oc_shell, batch_size=bs_m)
        out_c["ORACLE_object_centroid"] = {"acc": round(float(h_oc.mean()) * 100.0, 2)}
        hits_c["ORACLE_object_centroid"] = h_oc

        # Zero-NN & control arms (locked d_proj=192)
        for aname, Z, do_nb in steer_arms:
            mp = study.fit_procrustes_map(Z[tr_ids], H_B[tr_ids], D=192)
            v_fr = mp.transform(Z[d_ids], mode="centered_shell")
            h_fr = run_batched_swaps(study, model, tokenizer, seqs, subj_idxs, ell, b_ids, targs, origs, v_fr, batch_size=bs_m)
            acc = float(h_fr.mean())
            rec: Dict[str, Any] = {
                "acc": round(acc * 100.0, 2),
                "pct_of_self_swap": round(100.0 * acc / max(oracle_dh, 1e-6), 1),
            }
            if do_nb:
                v_nb = mp.transform(Z[null_b_donors], mode="centered_shell")
                h_nb = run_batched_swaps(study, model, tokenizer, seqs, subj_idxs, ell, b_ids, targs, origs, v_nb, batch_size=bs_m)
                mcn = study.exact_mcnemar_p(h_fr, h_nb)
                rec["null_b_acc"] = round(float(h_nb.mean()) * 100.0, 2)
                rec["lift_pp"] = round((acc - float(h_nb.mean())) * 100.0, 2)
                rec["p_mcnemar_vs_nb"] = float(mcn["p_two_sided"])
                hits_c[f"{aname}__null_b"] = h_nb
            out_c[aname] = rec
            hits_c[aname] = h_fr
        print(
            f"  [{mkey:11s} | {tag:10s} n={len(pairs):3d}] self_swap={oracle_dh*100:5.1f}% | "
            f"300M_U={out_c['ZeroNN_300M_D768_unred']['acc']:5.1f}% ({out_c['ZeroNN_300M_D768_unred']['pct_of_self_swap']:4.1f}%) | "
            f"1B_U={out_c['ZeroNN_1B_D768_unred']['acc']:5.1f}% ({out_c['ZeroNN_1B_D768_unred']['pct_of_self_swap']:4.1f}%) | "
            f"1B_B={out_c['ZeroNN_1B_D768_red']['acc']:5.1f}% | 0%Wiki={out_c['ZeroNN_200M_0pctWiki_D768_unred']['acc']:5.1f}% | "
            f"L3_B={out_c['ZeroNN_E6v4_L3_fc_blind']['acc']:5.1f}% | Haar={out_c['CTRL_Haar_Random']['acc']:4.1f}%",
            flush=True,
        )
        return out_c, hits_c

    for mkey, repo, npar in qwen_models:
        ell = caches[mkey]["meta"]["layer"]
        bs_m = _bs_for(npar)
        model, tokenizer = study._load_causal_lm(repo)
        seqs, subj_idxs, _ = safe_locate_all(study, tokenizer, e6_items)
        study.verify_hook_mechanics(model, tokenizer, seqs, subj_idxs, ell, mkey)

        H_B = caches[mkey]["H_e6"].astype(np.float64)
        mu_B = H_B[tr_ids].mean(axis=0, keepdims=True)
        r_cB = float(np.mean(np.linalg.norm(H_B[tr_ids] - mu_B, axis=1)))

        m_entry: Dict[str, Any] = {"meta": caches[mkey]["meta"]}
        # Cohort A: Unanimous ALL Qwen2.5 sizes
        if len(shared_all_pairs) >= 30:
            res_all, h_all = _eval_cohort(
                model, tokenizer, seqs, subj_idxs, ell, H_B, mu_B, r_cB,
                shared_all_pairs, shared_null_b, bs_m, "unam_all", mkey,
            )
            m_entry["unanimous_all"] = res_all
            unam_hits_by_model[mkey] = h_all

        # Cohort B: Unanimous >=1.5B sizes (for 1.5B..7B/14B)
        if mkey != "qwen25_0p5b" and len(shared_1p5_pairs) >= 30:
            res_1p5, h_1p5 = _eval_cohort(
                model, tokenizer, seqs, subj_idxs, ell, H_B, mu_B, r_cB,
                shared_1p5_pairs, shared_1p5_null_b, bs_m, "unam_ge1.5", mkey,
            )
            m_entry["unanimous_ge1p5"] = res_1p5
            unam1p5_hits_by_model[mkey] = h_1p5

        # Cohort C: Per-model recalled pool (capped at 450 deterministic pairs)
        own_ids = [i for i in fr_ids_all if caches[mkey]["base_correct"][i] and caches[mkey]["tok_valid"][i]]
        own_pairs = study.build_swap_pairs(e6_items, own_ids, seed=20261212)[:450]
        own_null_b = build_same_domain_diff_obj_null_donors(study, e6_items, own_pairs, own_ids, seed=2028)
        res_own, _ = _eval_cohort(
            model, tokenizer, seqs, subj_idxs, ell, H_B, mu_B, r_cB,
            own_pairs, own_null_b, bs_m, "own_pool", mkey,
        )
        m_entry["own_recalled_pool"] = res_own
        steer_results["by_model"][mkey] = m_entry

        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        study._maybe_cleanup_hf_cache(repo)

    # Paired bootstrap contrasts across Qwen2.5 sizes on unanimous cohorts!
    steer_contrasts: Dict[str, Any] = {}
    if len(unam_hits_by_model) >= 2:
        hi_q = q_keys[-1]
        lo_q = q_keys[0]
        steer_contrasts[f"unanimous_all_{hi_q}_vs_{lo_q}"] = {
            an: paired_boot_mcnemar(unam_hits_by_model[hi_q][an], unam_hits_by_model[lo_q][an])
            for an in unam_hits_by_model[hi_q]
            if not an.endswith("__null_b")
        }
    if len(unam1p5_hits_by_model) >= 2:
        hi_q = q_keys_ge1p5[-1]
        lo_q = q_keys_ge1p5[0]
        steer_contrasts[f"unanimous_ge1p5_{hi_q}_vs_{lo_q}"] = {
            an: paired_boot_mcnemar(unam1p5_hits_by_model[hi_q][an], unam1p5_hits_by_model[lo_q][an])
            for an in unam1p5_hits_by_model[hi_q]
            if not an.endswith("__null_b")
        }
    steer_results["paired_contrasts"] = steer_contrasts

    final_obj = {
        "meta": {
            "description": "Neural Model-Size Ladder (Pythia 70M->6.9B & Qwen2.5 0.5B->7B/14B) vs. Fixed Zero-NN Platonic Manifolds & Neural Anchors",
            "gpu_name": gpu_name,
            "vram_gb": round(vram_gb, 1),
            "layer_rule": "floor(0.25 * n_layers)",
            "d_proj_locked": 192,
            "pythia_models": [x[0] for x in PYTHIA_MODELS],
            "qwen25_models": [x[0] for x in qwen_models],
            "donors_sha256": sha256_file(donors_path),
            "dataset_sha256": sha256_file(ds_path),
            "corpus_sha256": sha256_file(corp_path),
            "elapsed_total_s": round(time.time() - t_start, 1),
        },
        "static_s2k_d192": static_s2k,
        "static_s2k_last_tok_d192": static_s2k_last,
        "static_s2k_d128": static_s2k_d128,
        "static_s2k_d256": static_s2k_d256,
        "static_e6_d192": static_e6,
        "static_trends": static_trends,
        "live_steering_qwen25": steer_results,
    }

    out_path = wdir / "results_model_size_ladder_gpu.json"
    out_path.write_text(json.dumps(final_obj, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {time.time()-t_start:.1f}s! Wrote {out_path} ({out_path.stat().st_size/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
