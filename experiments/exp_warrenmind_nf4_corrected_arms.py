#!/usr/bin/env python3
"""CORRECTED rung-3 arms, post Neutrino review (2026-12-28).

Fixes vs the published scripts:
1. METRIC: true match for held-out query i is archive row n_train+i.
   The published scripts scored row i (wrong-match retrieval).
   Chance@K = K/500 (=> @10 = 2/100, @400 = 80/100).
2. CROSS-FAMILY INPUT: each model tokenizes the chunk TEXT with its OWN
   tokenizer (Gemma no longer receives Qwen token IDs).
3. MATRICES SAVED: Za, Zb, R, SIM per layer pair -> npz (no re-run needed
   for future metric changes).

Arms (all GPU): same-family 384 NF4, same-family 768 NF4,
cross-family 384 (Gemma4-12B NF4 donor, native tokenizer).
Receipts: rung3c_<arm>.json ; matrices: rung3c_<arm>.npz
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
PCA_D = 256
MID_FRAC = 0.65
KS = [10, 50, 100, 250, 400]
CHANCE = {k: round(min(k, 500) / 500, 4) for k in KS}

def load_natural_lines():
    lines = []
    for path in ("/home/warrenmind/zero/corpus/shakespeare.txt",
                 "/home/warrenmind/zero/corpus/blake.txt",
                 "/home/warrenmind/zero/corpus/crowley.txt"):
        with open(path, encoding="utf-8", errors="replace") as f:
            lines += [l.strip() for l in f if l.strip() and len(l.strip()) > 40]
    return lines

def build_chunk_texts(tok, lines, L, n):
    stream = []
    for t in lines:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        if len(ids) < 8: continue
        stream.extend(ids); stream.append(tok.eos_token_id)
        if len(stream) >= n * L * 2: break
    chunks = [stream[i:i + L] for i in range(0, len(stream) - L + 1, L)][:n]
    texts = [tok.decode(c) for c in chunks]
    return chunks, texts

def get_centroids(model, inputs, layers, hs_offset):
    store = {}
    with torch.inference_mode():
        for ids in inputs:
            x = torch.tensor([ids], device=model.device)
            out = model(x, output_hidden_states=True)
            hs = out.hidden_states
            for ln in layers:
                store.setdefault(ln, []).append(hs[hs_offset + ln + 1][0].float().mean(0).cpu().numpy())
    return {ln: np.stack(v) for ln, v in store.items()}

def correct_metrics(SIM, n_train, ks):
    n_test = SIM.shape[1]
    entry = {}
    for k in ks:
        k_eff = min(k, SIM.shape[0])
        t1 = 0
        for i in range(n_test):
            top = np.argsort(-SIM[:, i])[:k_eff]
            if (n_train + i) in top: t1 += 1
        entry[f"top1@{k_eff}"] = t1
    mrr = 0.0
    for i in range(n_test):
        order = np.argsort(-SIM[:, i])
        rank = int(np.where(order == (n_train + i))[0][0]) + 1
        mrr += 1.0 / rank
    entry["mrr"] = round(mrr / n_test, 4)
    return entry

def run_arm(tag, donor_cfg, recip_cfg, L, n_chunks=500, per_model_tok=False):
    t00 = time.time()
    qtok = AutoTokenizer.from_pretrained("/home/warrenmind/models/Qwen2.5-1.5B-base")
    lines = load_natural_lines()
    chunks, texts = build_chunk_texts(qtok, lines, L, n_chunks)
    n_train = int(0.8 * len(chunks))
    print(f"[{tag}] L={L} chunks {len(chunks)} train {n_train}", flush=True)

    cached = {}
    for role, (path, quant, tok_path) in (("donor", donor_cfg), ("recip", recip_cfg)):
        if quant:
            qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                    bnb_4bit_compute_dtype=torch.bfloat16,
                                    bnb_4bit_use_double_quant=True)
            model = AutoModelForCausalLM.from_pretrained(path, quantization_config=qc,
                                                         attn_implementation="eager",
                                                         device_map={"": 0})
            print(f"[{tag}] {role} NF4 footprint {model.get_memory_footprint()/1e9:.2f} GB", flush=True)
        else:
            model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                                                         attn_implementation="eager").to("cuda")
        model.eval()
        tc = getattr(model.config, "text_config", model.config)
        n_layers = tc.num_hidden_layers
        atok = AutoTokenizer.from_pretrained(tok_path)
        if per_model_tok and role == "donor":
            inputs = [atok(t, add_special_tokens=False)["input_ids"] for t in texts]
        else:
            inputs = chunks
        t0 = time.time()
        with torch.inference_mode():
            _o = model(torch.tensor([inputs[0]], device=model.device), output_hidden_states=True)
        hs_off = len(_o.hidden_states) - (n_layers + 1)
        lay = sorted(set([int(n_layers * MID_FRAC) - 1, int(n_layers * MID_FRAC),
                          int(n_layers * MID_FRAC) + 1, n_layers - 2, n_layers - 1]))
        cached[role] = (get_centroids(model, inputs, lay, hs_off), lay, hs_off)
        print(f"[{tag}] {role} n_layers={n_layers} hs_off={hs_off} done t={time.time()-t0:.0f}s", flush=True)
        del model; torch.cuda.empty_cache()

    (Cd, lay_d, off_d), (Cr, lay_r, off_r) = cached["donor"], cached["recip"]
    pairs = list(zip(lay_d, lay_r))
    tr, te = slice(0, n_train), slice(n_train, len(chunks))
    receipt = {"config": {"L": L, "n_chunks": n_chunks, "ks": KS, "pca_d": PCA_D,
                          "chance@k": CHANCE, "n_train": n_train, "n_test": len(chunks) - n_train,
                          "metric": "true_match=n_train+i (Neutrino-corrected)",
                          "donor": donor_cfg[0], "recipient": recip_cfg[0],
                          "per_model_tokenization": bool(per_model_tok),
                          "layer_pairs": [[a, b] for a, b in pairs]},
               "layers": {}}
    npz = {}
    for la, lb in pairs:
        Xa, Xb = Cd[la], Cr[lb]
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
        entry = correct_metrics(SIM, n_train, KS)
        Qt = Q; Zt = Za[te]
        cos = np.sum(Qt * Zt, 1) / (np.linalg.norm(Qt, axis=1) * np.linalg.norm(Zt, axis=1) + 1e-9)
        entry["test_cos_mean"] = round(float(cos.mean()), 4)
        receipt["layers"][f"D{la}~R{lb}"] = entry
        npz[f"Za_D{la}"] = Za.astype(np.float32); npz[f"Zb_R{lb}"] = Zb.astype(np.float32)
        npz[f"R_D{la}"] = R.astype(np.float32); npz[f"SIM_D{la}"] = SIM.astype(np.float32)
        print(f"[{tag}] layer D{la}~R{lb}: " + json.dumps(entry), flush=True)
    receipt["wall_s"] = time.time() - t00
    json.dump(receipt, open(f"/home/warrenmind/zero50m/rung3c_{tag}.json", "w"), indent=1)
    np.savez_compressed(f"/home/warrenmind/zero50m/rung3c_{tag}.npz", **npz)
    print(f"[{tag}] WROTE receipt+matrices", flush=True)

Q1B5 = "/home/warrenmind/models/Qwen2.5-1.5B-base"
Q7B = "/home/warrenmind/models/Qwen2.5-7B-base"
G12 = "/home/warrenmind/models/gemma-4-12B"

run_arm("samefam_384", (Q7B, True, Q7B), (Q1B5, False, Q1B5), 384)
run_arm("samefam_768", (Q7B, True, Q7B), (Q1B5, False, Q1B5), 768)
run_arm("crossfam_384", (G12, True, G12), (Q1B5, False, Q1B5), 384, per_model_tok=True)
print("ALL-ARMS-DONE", flush=True)
