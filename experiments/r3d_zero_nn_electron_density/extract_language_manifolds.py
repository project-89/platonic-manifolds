#!/usr/bin/env python3
"""
Extract Zero-Template Real Language-Model Internal Representations for the
408 Frozen E7c FDA Drugs (Apple Silicon MPS / CPU).

Zero procedural text templates, zero molecular size/structure text!
Extracts two independent pretrained language manifolds:
  1. Qwen/Qwen2.5-1.5B (autoregressive decoder LLM, exact E7c bare prompt:
     "The pharmacological class of {drug} is", mid-layer hidden state L10/28 & L14/28,
     plus zero-shot next-token pharmacology recall audit!)
  2. microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext (PubMedBERT,
     bare drug name "{drug}" AND bare prompt, zero templates!)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

# Avoid mismatched torchvision binary in .venv (text-only models never need torchvision)
os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"
sys.modules["torchvision"] = None  # type: ignore[assignment]

import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
E7C_DATASET_PATH = REPO_ROOT / "experiments" / "zero_nn_e7_frontier" / "cache" / "e7c_molecules_dataset.json"
CACHE_DIR = HERE / "cache"


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@torch.no_grad()
def extract_biomedbert(items: List[Dict], device: str) -> Dict[str, np.ndarray]:
    model_id = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
    print(f"[Lang] Loading {model_id} on {device}...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, token=False)
    model = AutoModel.from_pretrained(model_id, token=False).to(device).eval()

    def _encode(texts: List[str], batch_size: int = 64) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            out = model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            vecs.append(pooled.cpu().float().numpy())
        return np.vstack(vecs).astype(np.float32)

    bare_names = [x["subject"] for x in items]
    bare_prompts = [x["primary_prompt"] for x in items]
    H_name = _encode(bare_names)
    H_prompt = _encode(bare_prompts)
    print(f"[Lang] BiomedBERT done in {time.time() - t0:.2f}s | shape={H_name.shape}")
    del model
    if device == "mps":
        torch.mps.empty_cache()
    return {
        "H_biomedbert_bare_name": H_name,
        "H_biomedbert_prompt": H_prompt,
    }


@torch.no_grad()
def extract_qwen25_15b(items: List[Dict], device: str) -> Dict[str, np.ndarray]:
    model_id = "Qwen/Qwen2.5-1.5B"
    print(f"[Lang] Loading {model_id} on {device}...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, token=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, token=False).to(device).eval()

    prompts = [x["primary_prompt"] for x in items]
    n_layers = model.config.num_hidden_layers  # 28
    # Mid-layers matching E7c (~32% and ~50% depth)
    l_early = max(1, int(round(0.32 * n_layers)))  # 9
    l_mid = max(1, int(round(0.50 * n_layers)))    # 14

    # First-token IDs for the 12 WHO ATC classes (for zero-shot recall audit)
    classes = sorted({x["object"] for x in items})
    cls_tok_ids = {}
    for c in classes:
        ids = tok.encode(" " + c, add_special_tokens=False)
        cls_tok_ids[c] = ids[0]

    h_early_list, h_mid_list = [], []
    zs_correct = []
    batch_size = 32
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tok(batch, padding=True, return_tensors="pt").to(device)
        out = model(**enc, output_hidden_states=True)
        # Left-padded -> last token index is -1!
        h_early_list.append(out.hidden_states[l_early][:, -1, :].cpu().float().numpy())
        h_mid_list.append(out.hidden_states[l_mid][:, -1, :].cpu().float().numpy())
        logits = out.logits[:, -1, :].cpu().float().numpy()
        for b_idx, row in enumerate(logits):
            true_c = items[i + b_idx]["object"]
            scores = {c: float(row[tid]) for c, tid in cls_tok_ids.items()}
            pred_c = max(scores, key=scores.get)
            zs_correct.append(int(pred_c == true_c))

    H_early = np.vstack(h_early_list).astype(np.float32)
    H_mid = np.vstack(h_mid_list).astype(np.float32)
    zs_arr = np.array(zs_correct, dtype=np.int32)
    print(
        f"[Lang] Qwen2.5-1.5B done in {time.time() - t0:.2f}s | "
        f"L{l_early} & L{l_mid} shape={H_early.shape} | "
        f"12-class zero-shot logit acc={zs_arr.mean():.3f} ({zs_arr.sum()}/{len(zs_arr)})"
    )
    del model
    if device == "mps":
        torch.mps.empty_cache()
    return {
        f"H_qwen25_15b_L{l_early}": H_early,
        f"H_qwen25_15b_L{l_mid}": H_mid,
        "qwen25_15b_zs_correct": zs_arr,
        "qwen25_15b_layers": np.array([l_early, l_mid], dtype=np.int32),
    }


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ds = json.loads(E7C_DATASET_PATH.read_text())
    items = ds["items"]
    device = get_device()
    print(f"[Lang] Extracting real zero-template language manifolds for {len(items)} FDA drugs (device={device})...")

    arrays: Dict[str, np.ndarray] = {}
    arrays.update(extract_biomedbert(items, device))
    arrays.update(extract_qwen25_15b(items, device))

    out_path = CACHE_DIR / "e7c_language_manifolds.npz"
    np.savez_compressed(out_path, **arrays)
    print(f"[Lang] Saved {out_path} -> keys={list(arrays.keys())}")


if __name__ == "__main__":
    main()
