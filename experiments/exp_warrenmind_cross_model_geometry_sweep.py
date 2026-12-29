#!/usr/bin/env python3
"""Rung 3 v4 — the sharpening sweep. Two escalations from v3:
  (1) archive-size sweep: Top-1 among k candidates, k in {10,50,100,250,400} + MRR@10
  (2) granularity sweep: chunk length L in {48, 96, 192, 384} tokens
One pair of model loads; natural anchors (Shakespeare+Blake+Crowley); PCA-256 chart
with Procrustes (the v3-best transport); 400 train / 100 held-out per length.
Receipts: ~/zero50m/rung3_v4.json
"""
import os
os.environ.setdefault("USE_KERNELS", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import json, math, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers.modeling_utils as _mu
_mu.caching_allocator_warmup = lambda *a, **k: None  # bench 16GB card + resident services: skip the warmup prealloc

torch.manual_seed(42); np.random.seed(42)
OUT = "/home/warrenmind/zero50m/rung3_v4.json"
A_PATH = "/home/warrenmind/models/Qwen2.5-7B-base"
B_PATH = "/home/warrenmind/models/Qwen2.5-1.5B-base"
N_CHUNKS = 500
PCA_D = 256
MID_FRAC = 0.65
LENGTHS = [48, 96, 192, 384]
KS = [10, 50, 100, 250, 400]

def load_natural_lines():
    lines = []
    for path in ("/home/warrenmind/zero/corpus/shakespeare.txt",
                 "/home/warrenmind/zero/corpus/blake.txt",
                 "/home/warrenmind/zero/corpus/crowley.txt"):
        with open(path, encoding="utf-8", errors="replace") as f:
            lines += [l.strip() for l in f if l.strip() and len(l.strip()) > 40]
    return lines

def build_chunks(tok, lines, L, n):
    stream = []
    for t in lines:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        if len(ids) < 8: continue
        stream.extend(ids); stream.append(tok.eos_token_id)
        if len(stream) >= n * L * 2: break
    return [stream[i:i + L] for i in range(0, len(stream) - L + 1, L)][:n]

def get_centroids(model, chunks, layers):
    store = {}
    with torch.inference_mode():
        for ids in chunks:
            x = torch.tensor([ids], device=model.device)
            out = model(x, output_hidden_states=True)
            hs = out.hidden_states
            for ln in layers:
                store.setdefault(ln, []).append(hs[ln + 1][0].float().mean(0).cpu().numpy())
    return {ln: np.stack(v) for ln, v in store.items()}

def main():
    t00 = time.time()
    tok = AutoTokenizer.from_pretrained(B_PATH)
    lines = load_natural_lines()
    print(f"natural lines: {len(lines)}", flush=True)
    results = {"config": {"n_chunks": N_CHUNKS, "lengths": LENGTHS, "ks": KS, "pca_d": PCA_D,
                          "anchors": "shakespeare+blake+crowley"}, "per_length": {}}

    for L in LENGTHS:
        chunks = build_chunks(tok, lines, L, N_CHUNKS)
        n_train = int(0.8 * len(chunks))
        print(f"L={L}: chunks {len(chunks)}, train {n_train}", flush=True)
        per_len = {"L": L, "n_train": n_train, "layers": {}}
        cached = {}
        for path, tag in ((A_PATH, "A7B"), (B_PATH, "B15B")):
            if tag == "A7B":
                # 7B fully on CPU: bf16 CPU kernels, no GPU residency, no offload hooks, no cap games
                model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                                                             attn_implementation="eager",
                                                             trust_remote_code=True)
            else:
                model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                                                             attn_implementation="eager",
                                                             trust_remote_code=True).to("cuda")
            model.eval()
            Lc = model.config.num_hidden_layers
            mid = int(Lc * MID_FRAC)
            layers = sorted(set([mid - 1, mid, mid + 1, Lc - 2, Lc - 1]))
            if tag == "A7B":
                LAYERS = layers
            cached[tag] = get_centroids(model, chunks, LAYERS)
            del model; torch.cuda.empty_cache()
            print(f"  {tag} done ({len(chunks)} fwd)", flush=True)

        tr, te = slice(0, n_train), slice(n_train, len(chunks))
        for ln in LAYERS:
            Xa, Xb = cached["A7B"][ln], cached["B15B"][ln]
            muA, muB = Xa[tr].mean(0, keepdims=True), Xb[tr].mean(0, keepdims=True)
            def pca_chart(Xm):
                mu = Xm[tr].mean(0, keepdims=True)
                C = (Xm[tr] - mu).T @ (Xm[tr] - mu) / (n_train - 1)
                w, V = np.linalg.eigh(C)
                idx = np.argsort(-w)[:PCA_D]
                return mu, V[:, idx]
            muA2, VA = pca_chart(Xa); muB2, VB = pca_chart(Xb)
            Za = (Xa - muA2) @ VA; Zb = (Xb - muB2) @ VB
            M = Zb[tr].T @ Za[tr]
            U, S, Vt = np.linalg.svd(M)
            R = U @ Vt
            Q = Zb[te] @ R
            Qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
            Sn = Za / (np.linalg.norm(Za, axis=1, keepdims=True) + 1e-9)
            SIM = Sn @ Qn.T  # [archive, n_test]; sim[d, i] = chunk d vs test query i
            entry = {}
            for k in KS:
                k_eff = min(k, len(chunks))
                t1 = 0
                for i in range(SIM.shape[1]):
                    top = np.argsort(-SIM[:, i])[:k_eff]
                    if i in top: t1 += 1
                entry[f"top1@{k_eff}"] = t1
            mrr = 0.0
            for i in range(SIM.shape[1]):
                order = np.argsort(-SIM[:, i])
                rank = int(np.where(order == i)[0][0]) + 1
                mrr += 1.0 / rank
            entry["mrr"] = round(mrr / SIM.shape[1], 4)
            Qt = Q; Zt = Za[te]
            cos = np.sum(Qt * Zt, 1) / (np.linalg.norm(Qt, axis=1) * np.linalg.norm(Zt, axis=1) + 1e-9)
            entry["test_cos_mean"] = round(float(cos.mean()), 4)
            per_len["layers"][str(ln)] = entry
        results["per_length"][str(L)] = per_len
        json.dump(results, open(OUT, "w"), indent=1)  # incremental receipt — a crash keeps what's done
        print(f"L={L} layers done: " + json.dumps(per_len["layers"][str(LAYERS[0])]), flush=True)

    results["wall_s"] = time.time() - t00
    json.dump(results, open(OUT, "w"), indent=1)
    print("WROTE", OUT, flush=True)

if __name__ == "__main__":
    main()
