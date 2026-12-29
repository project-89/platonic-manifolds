#!/usr/bin/env python3
"""Cross-family transport arm: Gemma 4 12B (NF4 donor, GPU) <-> Qwen2.5 1.5B
(bf16 recipient, GPU). Chunks bit-identical to banked runs (B tokenizer,
deterministic corpus, seed 42). L=384, 500 chunks.
Control: rung3_nf4_384.json (same-family 7B<->1.5B).
Handles the Gemma4UnifiedForConditionalGeneration wrapper: hidden_states
may carry tower prefixes — locate the text-decoder block by offset.
Receipt: ~/zero50m/rung3_gemma4_384.json
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import json, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import transformers.modeling_utils as _mu
_mu.caching_allocator_warmup = lambda *a, **k: None

torch.manual_seed(42); np.random.seed(42)
OUT = "/home/warrenmind/zero50m/rung3_gemma4_384.json"
A_PATH = "/home/warrenmind/models/gemma-4-12B"
B_PATH = "/home/warrenmind/models/Qwen2.5-1.5B-base"
N_CHUNKS = 500
PCA_D = 256
MID_FRAC = 0.65
L = 384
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

def get_centroids(model, chunks, layers, hs_offset):
    store = {}
    with torch.inference_mode():
        for ids in chunks:
            x = torch.tensor([ids], device=model.device)
            out = model(x, output_hidden_states=True)
            hs = out.hidden_states
            for ln in layers:
                store.setdefault(ln, []).append(hs[hs_offset + ln + 1][0].float().mean(0).cpu().numpy())
    return {ln: np.stack(v) for ln, v in store.items()}

def main():
    t00 = time.time()
    tok = AutoTokenizer.from_pretrained(B_PATH)
    lines = load_natural_lines()
    print(f"natural lines: {len(lines)}", flush=True)
    chunks = build_chunks(tok, lines, L, N_CHUNKS)
    n_train = int(0.8 * len(chunks))
    print(f"L={L}: chunks {len(chunks)}, train {n_train}", flush=True)

    cached = {}
    LAYERS = None
    HS_OFFSET = None
    for tag, path, bnb in (("A_gemma4_12B", A_PATH, True), ("B_qwen15B", B_PATH, False)):
        if bnb:
            qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                    bnb_4bit_compute_dtype=torch.bfloat16,
                                    bnb_4bit_use_double_quant=True)
            model = AutoModelForCausalLM.from_pretrained(path, quantization_config=qc,
                                                         attn_implementation="eager",
                                                         trust_remote_code=True,
                                                         device_map={"": 0})
            print(f"{tag} NF4 footprint: {model.get_memory_footprint()/1e9:.2f} GB", flush=True)
        else:
            model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                                                         attn_implementation="eager",
                                                         trust_remote_code=True).to("cuda")
        model.eval()
        # text-decoder layer count & hidden_states offset (wrapper probe)
        tc = getattr(model.config, "text_config", model.config)
        n_layers = tc.num_hidden_layers
        t0 = time.time()
        with torch.inference_mode():
            _out = model(torch.tensor([chunks[0]], device=model.device), output_hidden_states=True)
        n_hs = len(_out.hidden_states)
        HS_OFFSET = n_hs - (n_layers + 1)
        print(f"{tag}: n_layers={n_layers} len(hidden_states)={n_hs} offset={HS_OFFSET}", flush=True)
        lay = sorted(set([int(n_layers * MID_FRAC) - 1, int(n_layers * MID_FRAC),
                          int(n_layers * MID_FRAC) + 1, n_layers - 2, n_layers - 1]))
        cached[tag] = (get_centroids(model, chunks, lay, HS_OFFSET), lay)
        print(f"  {tag} done ({len(chunks)} fwd) t={time.time()-t0:.0f}s", flush=True)
        del model; torch.cuda.empty_cache()

    results = {"config": {"n_chunks": N_CHUNKS, "lengths": [L], "ks": KS, "pca_d": PCA_D,
                          "anchors": "shakespeare+blake+crowley",
                          "treatment": "A=Gemma4-12B NF4 bnb double-quant GPU; B=Qwen2.5-1.5B bf16 GPU; cross-family",
                          "hs_offset": HS_OFFSET},
               "per_length": {}}
    pairs = list(zip(cached["A_gemma4_12B"][1], cached["B_qwen15B"][1]))
    results["layer_pairs"] = [[a, b] for a, b in pairs]
    per_len = {"L": L, "n_train": n_train, "layers": {}}
    tr, te = slice(0, n_train), slice(n_train, len(chunks))
    for la, lb in pairs:
        Xa = cached["A_gemma4_12B"][0][la]
        Xb = cached["B_qwen15B"][0][lb]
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
        SIM = Sn @ Qn.T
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
        per_len["layers"][f"A{la}~B{lb}"] = entry
        print(f"  layer A{la}~B{lb}: " + json.dumps(entry), flush=True)
    results["per_length"][str(L)] = per_len
    results["wall_s"] = time.time() - t00
    json.dump(results, open(OUT, "w"), indent=1)
    print("WROTE", OUT, flush=True)

if __name__ == "__main__":
    main()
