#!/usr/bin/env python3
"""
Extract Zero-Template Pretrained Language Manifolds for All N=1,045 R3D v1 FDA Drugs
====================================================================================
Extracts:
  1. Qwen2.5-1.5B (bare prompt: "The pharmacological class of {Drug} is")
     at exact L10 (layer index 10/28) and L14 (layer index 14/28), last token.
  2. BiomedBERT (microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext)
     bare drug name "{Drug}" mean-pooled last hidden state (zero prompt templates!).
  3. Scrambled-Name Language Control (Opus G3): identical character multiset with
     deterministic interior character permutation on BiomedBERT bare names, proving
     alignment is to biomedical drug semantics rather than surface string length!

Note: Sets HF_TOKEN_PATH=/dev/null and blocks torchvision import so local cached
HuggingFace weights load cleanly without auth or ABI issues.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import List

os.environ.setdefault("HF_TOKEN_PATH", "/dev/null")
sys.modules["torchvision"] = None  # type: ignore[assignment]

import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / "cache"
COHORT_PATH = CACHE_DIR / "r3d_v1_cohort_dataset.json"


def scramble_drug_name(name: str, seed: int) -> str:
    """Deterministically scramble interior characters preserving length & case."""
    rng = np.random.default_rng(seed)
    chars = list(name.lower())
    if len(chars) > 2:
        mid = chars[1:-1]
        perm = rng.permutation(len(mid))
        scrambled = [chars[0]] + [mid[i] for i in perm] + [chars[-1]]
    else:
        scrambled = chars[::-1]
    out = "".join(scrambled)
    if out == name.lower() and len(chars) > 2:
        out = out[::-1]
    return out.capitalize()


@torch.no_grad()
def extract_qwen25(prompts: List[str], device: torch.device, batch_size: int = 32) -> dict[str, np.ndarray]:
    model_id = "Qwen/Qwen2.5-1.5B"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16 if device.type != "cpu" else torch.float32, local_files_only=True
    ).to(device).eval()

    n_layers = int(model.config.num_hidden_layers)
    # hidden_states[0] is embeddings; hidden_states[k] is output after transformer block k
    l10_idx = 10
    l14_idx = 14
    assert l14_idx <= n_layers, f"Expected >=14 layers, got {n_layers}"

    h10_list, h14_list = [], []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
        out = model(**enc, output_hidden_states=True, use_cache=False)
        # With left padding, last token index is -1 for every item!
        h10_list.append(out.hidden_states[l10_idx][:, -1, :].float().cpu().numpy())
        h14_list.append(out.hidden_states[l14_idx][:, -1, :].float().cpu().numpy())

    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    H10 = np.vstack(h10_list).astype(np.float32)
    H14 = np.vstack(h14_list).astype(np.float32)
    print(f"[Qwen2.5-1.5B] Extracted L{l10_idx}/{n_layers} & L{l14_idx}/{n_layers}: {H10.shape} in {time.time() - t0:.1f}s", flush=True)
    return {"H_qwen_L10": H10, "H_qwen_L14": H14}


@torch.no_grad()
def extract_biomedbert(texts: List[str], device: torch.device, batch_size: int = 64, tag: str = "bare") -> np.ndarray:
    model_id = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModel.from_pretrained(model_id, local_files_only=True).to(device).eval()

    out_list = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=32).to(device)
        out = model(**enc)
        # Mean-pool strictly over non-special content tokens (exclude [CLS] and [SEP] & padding)
        last = out.last_hidden_state  # (B, T, D)
        mask = enc["attention_mask"].clone()
        mask[:, 0] = 0
        seq_lens = enc["attention_mask"].sum(dim=1)
        for bi in range(mask.shape[0]):
            sep_pos = int(seq_lens[bi].item()) - 1
            if sep_pos > 0:
                mask[bi, sep_pos] = 0
        # Fallback to full attention mask if single-token edge case
        empty = mask.sum(dim=1) == 0
        if empty.any():
            mask[empty] = enc["attention_mask"][empty]
        mf = mask.unsqueeze(-1).float()
        pooled = (last * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        out_list.append(pooled.float().cpu().numpy())

    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    H = np.vstack(out_list).astype(np.float32)
    print(f"[BiomedBERT {tag}] Extracted {H.shape} in {time.time() - t0:.1f}s", flush=True)
    return H


def main() -> None:
    cohort = json.loads(COHORT_PATH.read_text())
    items = cohort["items"]
    N = len(items)
    prompts = [it["primary_prompt"] for it in items]
    bare_names = [it["subject"] for it in items]
    scrambled_names = [scramble_drug_name(it["subject"], seed=20261127 + i) for i, it in enumerate(items)]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[R3D v1 Lang] Extracting {N} drug language representations on device={device}...", flush=True)

    qwen = extract_qwen25(prompts, device=device)
    biob_bare = extract_biomedbert(bare_names, device=device, tag="bare_name")
    biob_scram = extract_biomedbert(scrambled_names, device=device, tag="scrambled_name_ctrl")

    out_path = CACHE_DIR / "r3d_v1_language_manifolds.npz"
    np.savez_compressed(
        out_path,
        H_qwen_L10=qwen["H_qwen_L10"],
        H_qwen_L14=qwen["H_qwen_L14"],
        H_biomedbert_bare=biob_bare,
        H_biomedbert_scrambled=biob_scram,
    )
    meta_path = CACHE_DIR / "r3d_v1_language_provenance.json"
    meta = {
        "n_molecules": N,
        "cohort_sha256": hashlib.sha256(COHORT_PATH.read_bytes()).hexdigest(),
        "npz_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        "models": {
            "qwen": "Qwen/Qwen2.5-1.5B (layers L10/28 and L14/28, last token, bare prompt)",
            "biomedbert": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext (content-token mean pool, bare drug name + scrambled control)",
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[R3D v1 Lang] Saved -> {out_path.name} (sha256={meta['npz_sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()
