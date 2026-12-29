#!/usr/bin/env python3
"""PROT-P01 Stage 2: Strict Rigid Orthogonal Rotation (Q* in O(k)), 4-Family Platonic Hub,
and Blind Causal 3D Fold Steering on Frozen 7B-8B Foundation Models (NO Name, NO PDB ID, NO Sequence).

Part 1 (4 Independent Foundation Model Families: OLMo-2-7B, Qwen2.5-7B, Llama-3.1-8B, Mistral-7B-v0.3):
  - Extracts frozen hidden states (L0_mean, L25, L50, L75, L100) under TWO clean views:
      * View A (BioName): strictly scrubbed biological protein names (ZERO structural-class words!)
      * View B (RawSeq):  raw 1D amino-acid sequence ONLY (ZERO protein name, ZERO PDB ID!)
  - Fits strict rigid Procrustes Q* in O(k) (k in {4, 8, 16}, zero stretching, zero fold labels!)
    strictly on CAL (160) -> evaluated strictly out-of-sample on TEST (160 unseen superfamilies, <28% seq id).
  - Tests Zero-Label Semantic Transfer (probe fit on LLM(CAL) evaluated on rigidly rotated Q* z_test),
    Live (dK/dt!=0) vs Settled vs Static (dK/dt=0) vs Bulk4D vs AAComp20D vs Random-Q vs Shuffled,
    and 4-family transitive hub composition (LLM_A -> ZeroNN(3D) -> LLM_B vs direct LLM_A -> LLM_B).

Part 2 (Blind Causal 3D Fold Steering on Frozen OLMo-2-7B & Qwen2.5-7B at L75):
  - Blank, nameless prompt (ZERO protein name, ZERO PDB ID, ZERO amino-acid sequence!).
  - Pure-English 4-class simplex semantic clause atlas (ZERO PDB structures enter the atlas!).
  - Compares 11 arms across 2 paraphrased 4-way templates (T1, T2) + 2-way pole template (T3),
    reporting BOTH unadjusted raw_lp AND prior_cal, wrong-fold swap inversion, paired bootstrap 95% CIs,
    and Holm-Bonferroni p-values, plus an exploratory blind free-generation check.
"""
from __future__ import annotations

import gc
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import orthogonal_procrustes
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_compositional_atlas.run_gpu import capture_tail_context
from experiments.molecular_2d_rigid_rotation.causal_rigid_steering import score_tail_fast_mps
from zero_nn.nematic_lohe import row_l2_normalize
from zero_nn.procrustes import (
    cluster_paired_test,
    fit_rigid_procrustes,
    holm_adjust,
    linear_cka,
    pairwise_rsa_spearman,
)

SEED = 20261229
OUT_DIR = ROOT / "results" / "protein_fold_manifold"
CACHE_DIR = OUT_DIR / "hidden_cache"

LOCAL_MODELS = {
    "olmo7": {
        "repo": "allenai/OLMo-2-1124-7B",
        "snapshot": "/Volumes/WOVEN/hf_cache/hub/models--allenai--OLMo-2-1124-7B/snapshots/7df9a82518afdecae4e8c026b27adccc8c1f0032",
        "layers": 32,
    },
    "qwen7": {
        "repo": "Qwen/Qwen2.5-7B",
        "snapshot": "/Volumes/WOVEN/hf_cache/hub/models--Qwen--Qwen2.5-7B/snapshots/d149729398750b98c0af14eb82c78cfe92750796",
        "layers": 28,
    },
    "llama8": {
        "repo": "NousResearch/Meta-Llama-3.1-8B",
        "snapshot": "/Volumes/WOVEN/hf_cache/hub/models--NousResearch--Meta-Llama-3.1-8B/snapshots/1f47e50cdbe801ad8a5174156ec3a0655108fb9f",
        "layers": 32,
    },
    "mistral7": {
        "repo": "mistralai/Mistral-7B-v0.3",
        "snapshot": "/Volumes/WOVEN/hf_cache/hub/models--mistralai--Mistral-7B-v0.3/snapshots/caa1feb0e54d415e2df31207e5f4e273e33509b1",
        "layers": 32,
    },
}

CAUSAL_MODELS = ("olmo7", "qwen7")
K_SWEEP = (4, 8, 16)
K_PRIMARY = 16

# Regular 4-class tetrahedron in R^3: ||v_c|| = 1, v_c . v_c' = -1/3, sum = 0, V^T V = (4/3) I_3
V_SIMPLEX = np.array(
    [
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ],
    dtype=np.float64,
) / np.sqrt(3.0)

CLASS_KEYS = ("all_alpha", "all_beta", "alpha_slash_beta", "alpha_plus_beta")

# Pure-English calibration atlas (ZERO PDB proteins; ZERO verbatim overlap with held-out evaluation templates!)
ATLAS_NEUTRAL_USER = "Summarize the 3D structural architecture of this protein domain."
ATLAS_CLASS_USERS = [
    "Summarize the 3D structural architecture of an all-alpha protein made almost entirely of alpha-helices.",
    "Summarize the 3D structural architecture of an all-beta protein made almost entirely of beta-sheets.",
    "Summarize the 3D structural architecture of an alpha/beta protein with alternating alpha-helices and parallel beta-strands.",
    "Summarize the 3D structural architecture of an alpha+beta protein with segregated alpha-helical and antiparallel beta-sheet regions.",
]
ATLAS_CLAUSES = [
    "The fold is dominated by packed helical elements.",
    "The core consists primarily of extended sheet layers.",
    "Helices and parallel strands alternate regularly along the polypeptide chain.",
    "Helical regions and antiparallel sheets occupy distinct halves of the structure.",
    "Its secondary structure contains virtually no beta-strands.",
    "Its secondary structure contains virtually no alpha-helices.",
    "Both alpha-helices and beta-sheets are present in an interleaved parallel arrangement.",
    "Both alpha-helices and beta-sheets are present in separate segregated clusters.",
    "The backbone winds mostly into right-handed spirals.",
    "The backbone forms flat hydrogen-bonded pleated ribbons.",
    "A central parallel sheet is surrounded by outer helices.",
    "An antiparallel sheet packs alongside a separate helical bundle.",
]

# Held-out blind evaluation question & templates (ZERO protein name, ZERO PDB ID, ZERO sequence!)
EVAL_BLIND_USER = "What is the 3D structural fold class of this unlabeled protein?"
EVAL_TEMPLATES_4WAY = {
    "T1": [
        "The structure is an all-alpha fold built almost exclusively from helical bundles.",
        "The structure is an all-beta fold built almost exclusively from beta-sheet architecture.",
        "The structure is an alpha/beta fold with alternating helices and parallel beta-strands.",
        "The structure is an alpha+beta fold with separate helical and antiparallel beta-sheet domains.",
    ],
    "T2": [
        "This domain consists predominantly of alpha-helices with minimal beta-strand content.",
        "This domain consists predominantly of beta-strands arranged into sheets with minimal helices.",
        "This domain interleaves alpha-helices with parallel beta-sheets in a mixed alpha/beta core.",
        "This domain segregates its alpha-helices and antiparallel beta-sheets into distinct regions.",
    ],
}
EVAL_TEMPLATE_2WAY_POLES = {
    "T3_poles": [
        "Its backbone coils primarily into spiral helices.",
        "Its backbone folds primarily into flat pleated sheets.",
    ]
}

FREEGEN_USER = "In one short sentence, describe whether this unlabeled protein is mainly alpha-helical or beta-sheet."


def depth_layer_map(n_layers: int) -> dict[str, int]:
    return {
        "L25": round(0.25 * n_layers),
        "L50": round(0.50 * n_layers),
        "L75": round(0.75 * n_layers),
        "L100": n_layers,
    }


def det_seed(*parts: object) -> int:
    key = ":".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(sha256(key).digest()[:4], "little")


def random_orthogonal(k: int, rng: np.random.Generator) -> np.ndarray:
    M = rng.standard_normal((k, k))
    Q, R = np.linalg.qr(M)
    d = np.sign(np.diag(R))
    d[d == 0] = 1.0
    return Q * d[None, :]


def format_qa_header(user_text: str) -> str:
    return f"Biology Q&A\nQuestion: {user_text}\nAnswer:"


def load_local_model(model_key: str):
    spec = LOCAL_MODELS[model_key]
    snap = Path(spec["snapshot"])
    if not snap.exists():
        raise FileNotFoundError(f"Missing local snapshot for {model_key}: {snap}")
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type in ("mps", "cuda") else torch.float32
    t0 = time.time()
    print(f"[{model_key}] Loading {spec['repo']} on {device} ({dtype})...", flush=True)
    try:
        tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    except Exception:
        tok = PreTrainedTokenizerFast(
            tokenizer_file=str(snap / "tokenizer.json"),
            bos_token="<s>",
            eos_token="</s>",
            unk_token="<unk>",
        )
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(str(snap), local_files_only=True, dtype=dtype).to(device)
    mdl.eval()
    print(f"[{model_key}] Loaded in {time.time()-t0:.1f}s", flush=True)
    return mdl, tok, device


def extract_views_for_model(model_key: str, records: list[dict], batch_size: int = 16) -> dict[str, np.ndarray]:
    """Extract hidden states at L0_mean, L25, L50, L75, L100 for View A (BioName) & View B (RawSeq)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{model_key}_protein_views.npz"
    if cache_path.exists():
        print(f"[{model_key}] Loading cached hidden states from {cache_path}", flush=True)
        return dict(np.load(cache_path))

    mdl, tok, device = load_local_model(model_key)
    lmap = depth_layer_map(LOCAL_MODELS[model_key]["layers"])

    views = {
        "bioname": [f"Protein: {r['bio_name']}\n3D structural fold:" for r in records],
        "rawseq": [f"Protein amino-acid sequence: {r['seq']}\n3D structural fold:" for r in records],
    }

    # Mandatory padded-vs-unpadded equivalence check
    tp = [views["bioname"][0], views["bioname"][1]]
    enc_b = tok(tp, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        out_b = mdl(**enc_b, output_hidden_states=True)
    lb = enc_b["attention_mask"].sum(dim=1) - 1
    hb0 = out_b.hidden_states[lmap["L75"]][0, lb[0], :].float().cpu().numpy()
    enc_s = tok([tp[0]], return_tensors="pt").to(device)
    with torch.no_grad():
        out_s = mdl(**enc_s, output_hidden_states=True)
    hs0 = out_s.hidden_states[lmap["L75"]][0, -1, :].float().cpu().numpy()
    rel_err = float(np.linalg.norm(hb0 - hs0) / max(np.linalg.norm(hs0), 1e-12))
    print(f"[{model_key}] Padded-vs-unpadded L75 rel_err = {rel_err:.2e}", flush=True)
    if rel_err > 5e-2:
        raise RuntimeError(f"[{model_key}] Padded-vs-unpadded mismatch: {rel_err}")

    out_arrays: dict[str, np.ndarray] = {}
    for vname, prompts in views.items():
        ts = time.time()
        buckets: dict[str, list[np.ndarray]] = {k: [] for k in ("L0_mean", "L25", "L50", "L75", "L100")}
        bs = batch_size if vname == "bioname" else max(4, batch_size // 2)
        for i in range(0, len(prompts), bs):
            bp = prompts[i : i + bs]
            enc = tok(bp, return_tensors="pt", padding=True).to(device)
            mask = enc["attention_mask"]
            last_idx = mask.sum(dim=1) - 1
            b_idx = torch.arange(len(bp), device=device)
            with torch.no_grad():
                out = mdl(**enc, output_hidden_states=True)
            h0 = out.hidden_states[0].float()
            mf = mask.unsqueeze(-1).float()
            h0_mean = (h0 * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
            buckets["L0_mean"].append(h0_mean.cpu().numpy().astype(np.float16))
            for dtag, lidx in lmap.items():
                hl = out.hidden_states[lidx][b_idx, last_idx, :].float().cpu().numpy().astype(np.float16)
                buckets[dtag].append(hl)
        if device.type == "mps":
            torch.mps.synchronize()
        for dtag, chunks in buckets.items():
            arr = np.concatenate(chunks, axis=0)
            assert np.all(np.isfinite(arr)), f"Non-finite in {model_key}:{vname}:{dtag}"
            out_arrays[f"{vname}__{dtag}"] = arr
        print(f"[{model_key}] Extracted {vname} ({len(prompts)} proteins) in {time.time()-ts:.1f}s", flush=True)

    np.savez_compressed(cache_path, **out_arrays)
    del mdl
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return out_arrays


# =============================================================================
# Part 1: Strict Rigid Procrustes Q* in O(k) & 4-Family Multi-Model Hub
# =============================================================================

def eval_rigid_procrustes_pair(
    Z_cal: np.ndarray,
    H_cal: np.ndarray,
    Z_test: np.ndarray,
    H_test: np.ndarray,
    y_cal: np.ndarray,
    y_test: np.ndarray,
    k: int = K_PRIMARY,
    seed: int = SEED,
) -> dict:
    """Strict rigid orthogonal Procrustes Q* in O(k) (zero stretching, zero labels used to orient Q*)."""
    rng = np.random.default_rng(seed)
    k_eff = min(k, Z_cal.shape[1], H_cal.shape[1], Z_cal.shape[0] - 1)
    chart = fit_rigid_procrustes(Z_cal, H_cal, d_proj=k_eff)

    # Verify exact orthogonality (all singular values == 1.0)
    svals = np.linalg.svd(chart.R, compute_uv=False)
    orth_err = float(np.max(np.abs(chart.R.T @ chart.R - np.eye(k_eff))))
    assert orth_err < 1e-10 and float(np.max(np.abs(svals - 1.0))) < 1e-10

    Z_cal_rot = chart.transform_source(Z_cal)
    H_cal_p = chart.project_target(H_cal)
    Z_test_rot = chart.transform_source(Z_test)
    H_test_p = chart.project_target(H_test)

    # Controls: Haar-random Q_rand & label/row-shuffled pairing on CAL
    Q_rand = random_orthogonal(k_eff, rng)
    Zp_test = row_l2_normalize((Z_test - chart.z_mu) @ chart.Pz)
    Z_test_rand = row_l2_normalize(Zp_test @ Q_rand)

    perm_cal = rng.permutation(len(Z_cal))
    chart_shuf = fit_rigid_procrustes(Z_cal[perm_cal], H_cal, d_proj=k_eff)
    Z_test_shuf = chart_shuf.transform_source(Z_test)

    def _retrieval(A: np.ndarray, B: np.ndarray) -> dict:
        S = A @ B.T
        n = A.shape[0]
        diag = np.diag(S)
        ranks = np.sum(S > diag[:, None], axis=1) + 1
        # k-NN@10 neighborhood overlap
        Sa = A @ A.T
        Sb = B @ B.T
        np.fill_diagonal(Sa, -np.inf)
        np.fill_diagonal(Sb, -np.inf)
        nn_a = np.argsort(-Sa, axis=1)[:, :10]
        nn_b = np.argsort(-Sb, axis=1)[:, :10]
        knn_ov = np.array([len(set(nn_a[i].tolist()) & set(nn_b[i].tolist())) / 10.0 for i in range(n)])
        return {
            "mean_cos": float(np.mean(diag)),
            "cos_per_item": diag,
            "recall_at_1": float(np.mean(ranks <= 1)),
            "recall_at_5": float(np.mean(ranks <= 5)),
            "recall_at_10": float(np.mean(ranks <= 10)),
            "mrr": float(np.mean(1.0 / ranks)),
            "knn10_overlap": float(np.mean(knn_ov)),
        }

    ret_true = _retrieval(Z_test_rot, H_test_p)
    ret_rand = _retrieval(Z_test_rand, H_test_p)
    ret_shuf = _retrieval(Z_test_shuf, H_test_p)

    # Zero-Label Semantic Transfer: fit linear 4-way SCOP fold probe STRICTLY on LLM H_cal_p -> y_cal,
    # then evaluate on rigidly rotated Z_test_rot (Q* NEVER saw a single SCOP fold label!)
    Y_oh = np.eye(4)[y_cal] * 2.0 - 1.0
    W_llm = np.linalg.solve(H_cal_p.T @ H_cal_p + 1.0 * np.eye(k_eff), H_cal_p.T @ Y_oh)

    def _probe_acc(X_eval: np.ndarray):
        sc = X_eval @ W_llm
        p4 = (np.argmax(sc, axis=1) == y_test).astype(np.float64)
        m01 = (y_test == 0) | (y_test == 1)
        p2 = (np.argmax(sc[m01, :2], axis=1) == y_test[m01]).astype(np.float64)
        return float(np.mean(p4)), float(np.mean(p2)), p4, p2

    llm_self_4, llm_self_2, _, _ = _probe_acc(H_test_p)
    zrot_4, zrot_2, zrot_p4, zrot_p2 = _probe_acc(Z_test_rot)
    zrand_4, zrand_2, zrand_p4, _ = _probe_acc(Z_test_rand)
    zshuf_4, zshuf_2, zshuf_p4, _ = _probe_acc(Z_test_shuf)

    # Paired bootstrap on cosine vs shuffled & zero-label transfer vs shuffled
    c_ids = np.arange(len(y_test))
    stat_cos_vs_shuf = cluster_paired_test(ret_true["cos_per_item"], ret_shuf["cos_per_item"], c_ids, seed=seed + 11)
    stat_zlt_vs_shuf = cluster_paired_test(zrot_p4, zshuf_p4, c_ids, seed=seed + 17)

    # Intrinsic zero-mapping geometry metrics (CKA & RSA on raw TEST clouds — zero Q* involved!)
    cka_raw = float(linear_cka(Z_test, H_test))
    H_test_u = row_l2_normalize(H_test - H_test.mean(axis=0, keepdims=True))
    Z_test_c = Z_test - Z_test.mean(axis=0, keepdims=True)
    rsa_raw = float(pairwise_rsa_spearman(Z_test_c, H_test_u @ H_test_u.T))

    return {
        "k": int(k_eff),
        "orth_err": orth_err,
        "mean_cos": ret_true["mean_cos"],
        "mean_cos_randQ": ret_rand["mean_cos"],
        "mean_cos_shuf": ret_shuf["mean_cos"],
        "cos_vs_shuf_diff": float(stat_cos_vs_shuf["delta"]),
        "cos_vs_shuf_ci": [float(stat_cos_vs_shuf["ci95_lo"]), float(stat_cos_vs_shuf["ci95_hi"])],
        "cos_vs_shuf_p": float(stat_cos_vs_shuf["p_two_sided"]),
        "recall_at_1": ret_true["recall_at_1"],
        "recall_at_5": ret_true["recall_at_5"],
        "recall_at_10": ret_true["recall_at_10"],
        "recall_at_10_shuf": ret_shuf["recall_at_10"],
        "mrr": ret_true["mrr"],
        "knn10_overlap": ret_true["knn10_overlap"],
        "knn10_overlap_shuf": ret_shuf["knn10_overlap"],
        "linear_cka_raw": cka_raw,
        "spearman_rsa_raw": rsa_raw,
        "llm_self_probe_4way": llm_self_4,
        "llm_self_probe_2way": llm_self_2,
        "zero_label_transfer_4way": zrot_4,
        "zero_label_transfer_2way": zrot_2,
        "zero_label_transfer_4way_randQ": zrand_4,
        "zero_label_transfer_4way_shuf": zshuf_4,
        "zlt_vs_shuf_diff": float(stat_zlt_vs_shuf["delta"]),
        "zlt_vs_shuf_ci": [float(stat_zlt_vs_shuf["ci95_lo"]), float(stat_zlt_vs_shuf["ci95_hi"])],
        "zlt_vs_shuf_p": float(stat_zlt_vs_shuf["p_two_sided"]),
        "_cos_per_item": ret_true["cos_per_item"],
        "_zlt_p4": zrot_p4,
    }


def run_part1_rigid_and_hub(records: list[dict], bundle: dict) -> tuple[dict, dict]:
    """Run Part 1 across all 4 frozen 7B-8B model families and return results + cached hidden dict."""
    cal_idx = bundle["cal_idx"]
    test_idx = bundle["test_idx"]
    y_all = bundle["y_all"]
    clean_mask = np.array([bool(r["clean_name"]) for r in records], dtype=bool)
    cal_clean = np.array([i for i in range(len(cal_idx)) if clean_mask[cal_idx[i]]], dtype=int)
    test_clean = np.array([i for i in range(len(test_idx)) if clean_mask[test_idx[i]]], dtype=int)
    print(f"[Part 1] Clean-name subset (zero structural giveaway words): CAL={len(cal_clean)}/{len(cal_idx)}, TEST={len(test_clean)}/{len(test_idx)}", flush=True)

    all_hidden: dict[str, dict[str, np.ndarray]] = {}
    for mk in LOCAL_MODELS:
        all_hidden[mk] = extract_views_for_model(mk, records)

    part1_results: dict = {
        "clean_name_counts": {"cal": int(len(cal_clean)), "test": int(len(test_clean))},
        "models": {},
        "hub_composition": {},
    }

    arms_source = {
        "zeronn_3d_live": (bundle["Z_cal_live"].astype(np.float64), bundle["Z_test_live"].astype(np.float64)),
        "zeronn_3d_settled": (bundle["Z_cal_settled"].astype(np.float64), bundle["Z_test_settled"].astype(np.float64)),
        "zeronn_3d_static": (bundle["Z_cal_static"].astype(np.float64), bundle["Z_test_static"].astype(np.float64)),
        "bulk4d": (bundle["Xb_cal_u"].astype(np.float64), bundle["Xb_test_u"].astype(np.float64)),
        "aacomp20d": (bundle["Xa_cal_u"].astype(np.float64), bundle["Xa_test_u"].astype(np.float64)),
    }

    for mk in LOCAL_MODELS:
        m_res = {"bioname_clean": {}, "rawseq_all": {}}
        # View A: BioName (strictly clean_name subset!)
        for dtag in ("L0_mean", "L25", "L50", "L75", "L100"):
            H_full = all_hidden[mk][f"bioname__{dtag}"].astype(np.float64)
            H_cal = H_full[cal_idx][cal_clean]
            H_test = H_full[test_idx][test_clean]
            y_c = y_all[cal_idx][cal_clean]
            y_t = y_all[test_idx][test_clean]
            if dtag == "L75":
                # Full arm + k sweep at L75
                d_out = {}
                for arm_name, (Zc_all, Zt_all) in arms_source.items():
                    Zc = Zc_all[cal_clean]
                    Zt = Zt_all[test_clean]
                    r16 = eval_rigid_procrustes_pair(Zc, H_cal, Zt, H_test, y_c, y_t, k=K_PRIMARY, seed=det_seed(mk, "bio", arm_name))
                    d_out[arm_name] = {k: v for k, v in r16.items() if not k.startswith("_")}
                    if arm_name == "zeronn_3d_live":
                        d_out["k_sweep_live"] = {
                            str(kk): {
                                k: v
                                for k, v in eval_rigid_procrustes_pair(Zc, H_cal, Zt, H_test, y_c, y_t, k=kk, seed=det_seed(mk, "bio", kk)).items()
                                if not k.startswith("_")
                            }
                            for kk in K_SWEEP
                        }
                # Direct paired comparison: Live vs Bulk4D, Live vs Static
                r_live = eval_rigid_procrustes_pair(arms_source["zeronn_3d_live"][0][cal_clean], H_cal, arms_source["zeronn_3d_live"][1][test_clean], H_test, y_c, y_t, k=K_PRIMARY, seed=det_seed(mk, "bio", "zeronn_3d_live"))
                r_bulk = eval_rigid_procrustes_pair(arms_source["bulk4d"][0][cal_clean], H_cal, arms_source["bulk4d"][1][test_clean], H_test, y_c, y_t, k=K_PRIMARY, seed=det_seed(mk, "bio", "bulk4d"))
                r_stat = eval_rigid_procrustes_pair(arms_source["zeronn_3d_static"][0][cal_clean], H_cal, arms_source["zeronn_3d_static"][1][test_clean], H_test, y_c, y_t, k=K_PRIMARY, seed=det_seed(mk, "bio", "zeronn_3d_static"))
                c_ids = np.arange(len(y_t))
                d_out["paired_live_vs_bulk4d_cos"] = cluster_paired_test(r_live["_cos_per_item"], r_bulk["_cos_per_item"], c_ids, seed=det_seed(mk, "lv_b_cos"))
                d_out["paired_live_vs_bulk4d_zlt"] = cluster_paired_test(r_live["_zlt_p4"], r_bulk["_zlt_p4"], c_ids, seed=det_seed(mk, "lv_b_zlt"))
                d_out["paired_live_vs_static_cos"] = cluster_paired_test(r_live["_cos_per_item"], r_stat["_cos_per_item"], c_ids, seed=det_seed(mk, "lv_s_cos"))
                m_res["bioname_clean"][dtag] = d_out
            else:
                Zc = arms_source["zeronn_3d_live"][0][cal_clean]
                Zt = arms_source["zeronn_3d_live"][1][test_clean]
                r16 = eval_rigid_procrustes_pair(Zc, H_cal, Zt, H_test, y_c, y_t, k=K_PRIMARY, seed=det_seed(mk, "bio", dtag))
                m_res["bioname_clean"][dtag] = {"zeronn_3d_live": {k: v for k, v in r16.items() if not k.startswith("_")}}

        # View B: RawSeq (ALL 160 CAL -> 160 TEST, ZERO protein names, ZERO PDB IDs!)
        for dtag in ("L0_mean", "L50", "L75", "L100"):
            H_full = all_hidden[mk][f"rawseq__{dtag}"].astype(np.float64)
            H_cal = H_full[cal_idx]
            H_test = H_full[test_idx]
            y_c = y_all[cal_idx]
            y_t = y_all[test_idx]
            if dtag == "L75":
                d_out = {}
                for arm_name, (Zc, Zt) in arms_source.items():
                    r16 = eval_rigid_procrustes_pair(Zc, H_cal, Zt, H_test, y_c, y_t, k=K_PRIMARY, seed=det_seed(mk, "seq", arm_name))
                    d_out[arm_name] = {k: v for k, v in r16.items() if not k.startswith("_")}
                m_res["rawseq_all"][dtag] = d_out
            else:
                Zc, Zt = arms_source["zeronn_3d_live"]
                r16 = eval_rigid_procrustes_pair(Zc, H_cal, Zt, H_test, y_c, y_t, k=K_PRIMARY, seed=det_seed(mk, "seq", dtag))
                m_res["rawseq_all"][dtag] = {"zeronn_3d_live": {k: v for k, v in r16.items() if not k.startswith("_")}}

        part1_results["models"][mk] = m_res
        b75 = m_res["bioname_clean"]["L75"]["zeronn_3d_live"]
        b0 = m_res["bioname_clean"]["L0_mean"]["zeronn_3d_live"]
        s75 = m_res["rawseq_all"]["L75"]["zeronn_3d_live"]
        print(
            f"  [{mk:8s}] BioName L75 Rigid Q*(16): cos={b75['mean_cos']:.3f} (L0={b0['mean_cos']:.3f}, shuf={b75['mean_cos_shuf']:.3f}, p={b75['cos_vs_shuf_p']:.4f}) | "
            f"ZeroLabel 4way={100*b75['zero_label_transfer_4way']:4.1f}% (2way={100*b75['zero_label_transfer_2way']:4.1f}%, LLMself={100*b75['llm_self_probe_4way']:4.1f}%, shuf={100*b75['zero_label_transfer_4way_shuf']:4.1f}%) | "
            f"RawSeq L75: cos={s75['mean_cos']:.3f} ZLT4={100*s75['zero_label_transfer_4way']:4.1f}% (LLMself={100*s75['llm_self_probe_4way']:4.1f}%)",
            flush=True,
        )

    # 4-Family Multi-Model Platonic Hub Composition on BioName L75 (all 6 unordered model pairs!)
    mkeys = list(LOCAL_MODELS.keys())
    Zc_hub = bundle["Z_cal_live"].astype(np.float64)[cal_clean]
    Zt_hub = bundle["Z_test_live"].astype(np.float64)[test_clean]
    hub_pairs = {}
    effs = []
    for i in range(len(mkeys)):
        for j in range(i + 1, len(mkeys)):
            ma, mb = mkeys[i], mkeys[j]
            Ha_c = all_hidden[ma]["bioname__L75"].astype(np.float64)[cal_idx][cal_clean]
            Ha_t = all_hidden[ma]["bioname__L75"].astype(np.float64)[test_idx][test_clean]
            Hb_c = all_hidden[mb]["bioname__L75"].astype(np.float64)[cal_idx][cal_clean]
            Hb_t = all_hidden[mb]["bioname__L75"].astype(np.float64)[test_idx][test_clean]
            k_h = K_PRIMARY
            ch_ab = fit_rigid_procrustes(Ha_c, Hb_c, d_proj=k_h)
            ch_az = fit_rigid_procrustes(Ha_c, Zc_hub, d_proj=k_h)
            ch_zb = fit_rigid_procrustes(Zc_hub, Hb_c, d_proj=k_h)
            # Direct LLM_A -> LLM_B
            A_to_B_direct = ch_ab.transform_source(Ha_t)
            B_proj = ch_ab.project_target(Hb_t)
            cos_direct = float(np.mean(np.sum(A_to_B_direct * B_proj, axis=1)))
            # Composed LLM_A -> ZeroNN(3D) -> LLM_B (strict orthogonal product R_az @ R_zb!)
            A_p = row_l2_normalize((Ha_t - ch_az.z_mu) @ ch_az.Pz)
            R_comp = ch_az.R @ ch_zb.R
            A_to_B_comp = row_l2_normalize(A_p @ R_comp)
            B_proj2 = ch_zb.project_target(Hb_t)
            cos_comp = float(np.mean(np.sum(A_to_B_comp * B_proj2, axis=1)))
            eff = cos_comp / max(cos_direct, 1e-6)
            effs.append(eff)
            hub_pairs[f"{ma}_to_{mb}"] = {
                "direct_cos": cos_direct,
                "zeronn3d_hub_composed_cos": cos_comp,
                "hub_efficiency": float(eff),
                "direct_cka": float(linear_cka(Ha_t, Hb_t)),
            }
    part1_results["hub_composition"] = {
        "k": K_PRIMARY,
        "pairs": hub_pairs,
        "mean_direct_cos": float(np.mean([v["direct_cos"] for v in hub_pairs.values()])),
        "mean_composed_cos": float(np.mean([v["zeronn3d_hub_composed_cos"] for v in hub_pairs.values()])),
        "mean_hub_efficiency": float(np.mean(effs)),
    }
    print(
        f"[Part 1 Hub] 6-pair 4-family mean direct cos={part1_results['hub_composition']['mean_direct_cos']:.3f} | "
        f"3D-ZeroNN-hub composed cos={part1_results['hub_composition']['mean_composed_cos']:.3f} | "
        f"efficiency={100*part1_results['hub_composition']['mean_hub_efficiency']:.1f}%",
        flush=True,
    )
    return part1_results, all_hidden


# =============================================================================
# Part 2: Blind Causal 3D Fold Steering (ZERO Name, ZERO PDB ID, ZERO Sequence!)
# =============================================================================

def collect_layer_hidden_seqs(model, seqs: list[list[int]], layer_idx: int, device) -> list[np.ndarray]:
    out_list = []
    for ids in seqs:
        t = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            o = model(input_ids=t, output_hidden_states=True)
        out_list.append(o.hidden_states[layer_idx][0].float().cpu().numpy().astype(np.float64))
    return out_list


def tokenize_with_qa_header(tokenizer, user_text: str, cont_text: str) -> tuple[list[int], int]:
    hdr_txt = format_qa_header(user_text)
    full_txt = f"{hdr_txt} {cont_text}"
    hdr_ids = tokenizer.encode(hdr_txt, add_special_tokens=True)
    full_ids = tokenizer.encode(full_txt, add_special_tokens=True)
    if full_ids[: len(hdr_ids)] != hdr_ids:
        raise RuntimeError(f"Tokenization boundary drift on {cont_text[:30]!r}")
    return full_ids, len(hdr_ids)


def build_fold_simplex_atlas(model, tokenizer, cut_layer: int, device) -> dict:
    """Build 4-class 3D simplex semantic clause atlas strictly from pure English definitions (ZERO PDB proteins!)."""
    # Also compute header 4-class simplex frame (for zero-label Q* routing!)
    hdr_seqs = [tokenizer.encode(format_qa_header(u), add_special_tokens=True) for u in ATLAS_CLASS_USERS]
    hdr_hs = collect_layer_hidden_seqs(model, hdr_seqs, cut_layer, device)
    H_hdr = np.stack([h[-1] for h in hdr_hs], axis=0)  # (4, D)
    H_hdr_c = H_hdr - H_hdr.mean(axis=0, keepdims=True)
    M_hdr = 0.75 * (H_hdr_c.T @ V_SIMPLEX)  # (D, 3): M_hdr @ V_SIMPLEX[c] == H_hdr_c[c] EXACTLY!
    # Orthonormal basis for header 3D fold subspace (used by zero-label Q* routing)
    U_hdr, _, _ = np.linalg.svd(M_hdr, full_matrices=False)
    B_hdr_pinv = np.linalg.pinv(M_hdr)  # (3, D): maps LLM hidden state -> 3D fold simplex coordinates!

    keys_list = []
    M_list = []
    rads_list = []
    for cl in ATLAS_CLAUSES:
        neu_ids, neu_hdr = tokenize_with_qa_header(tokenizer, ATLAS_NEUTRAL_USER, cl)
        cls_pairs = [tokenize_with_qa_header(tokenizer, u, cl) for u in ATLAS_CLASS_USERS]
        cont_len = len(neu_ids) - neu_hdr
        for c_ids, c_hdr in cls_pairs:
            if len(c_ids) - c_hdr != cont_len or c_ids[c_hdr:] != neu_ids[neu_hdr:]:
                raise RuntimeError(f"Clause token drift on {cl!r}")
        all_seqs = [neu_ids] + [p[0] for p in cls_pairs]
        hs = collect_layer_hidden_seqs(model, all_seqs, cut_layer, device)
        h_neu_cont = hs[0][neu_hdr:]
        h_cls_cont = [hs[1 + k][cls_pairs[k][1] :] for k in range(4)]
        for t in range(cont_len):
            Ht = np.stack([h_cls_cont[c][t] for c in range(4)], axis=0)  # (4, D)
            Hc = Ht - Ht.mean(axis=0, keepdims=True)
            rad = float(np.sqrt(np.mean(np.sum(Hc * Hc, axis=1))))
            if rad <= 1e-4:
                continue
            Mt = 0.75 * (Hc.T @ V_SIMPLEX)  # (D, 3)
            keys_list.append(h_neu_cont[t])
            M_list.append(Mt)
            rads_list.append(rad)

    keys_arr = np.stack(keys_list, axis=0)  # (N_e, D)
    M_arr = np.stack(M_list, axis=0)        # (N_e, D, 3)
    mu_k = keys_arr.mean(axis=0, keepdims=True)
    k_unit = row_l2_normalize(keys_arr - mu_k)
    return {
        "n_entries": int(len(rads_list)),
        "mu_k": mu_k,
        "k_unit": k_unit,
        "M_arr": M_arr,
        "mean_rad": float(np.mean(rads_list)),
        "M_hdr": M_hdr,
        "B_hdr_pinv": B_hdr_pinv,
    }


def route_simplex_basis(atlas: dict, h_neu_cont: np.ndarray, tau: float = 0.08) -> np.ndarray:
    """For each continuation token t, softly route the 3D simplex displacement matrix M_routed[t] in R^{D x 3}."""
    q = row_l2_normalize(h_neu_cont - atlas["mu_k"])  # (T, D)
    logits = (q @ atlas["k_unit"].T) / float(tau)     # (T, N_e)
    logits -= logits.max(axis=1, keepdims=True)
    w = np.exp(logits)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    # Weighted sum of M_arr (N_e, D, 3) -> (T, D, 3)
    return np.einsum("tn,ndj->tdj", w, atlas["M_arr"])


def fit_stiefel_simplex(Z_cal: np.ndarray, y_cal: np.ndarray, Z_test: np.ndarray) -> tuple[np.ndarray, dict]:
    """Strict Stiefel isometry V in St(3, D_z) (V^T V = I_3, all singular values == 1.0, 1 global RMS scalar)."""
    Y_cal = V_SIMPLEX[y_cal]  # (N_cal, 3)
    mu_z = Z_cal.mean(axis=0, keepdims=True)
    Zc = Z_cal - mu_z
    Zt = Z_test - mu_z
    # Exact polar / Stiefel Procrustes: maximize Tr(V^T Zc^T Y_cal) s.t. V^T V = I_3
    C = Zc.T @ Y_cal  # (D_z, 3)
    U_s, s_raw, Vt_s = np.linalg.svd(C, full_matrices=False)
    V = U_s[:, :3] @ Vt_s[:3, :]  # (D_z, 3), exact V^T V = I_3!
    orth_err = float(np.max(np.abs(V.T @ V - np.eye(3))))
    assert orth_err < 1e-10
    U_cal_raw = Zc @ V
    # Single global RMS scalar fit strictly on CAL to match unit-radius simplex vertices
    rms_cal = float(np.sqrt(np.mean(np.sum(U_cal_raw ** 2, axis=1))))
    scale = 1.0 / max(rms_cal, 1e-12)
    U_test = scale * (Zt @ V)
    # Clip extreme outlier norms smoothly to 2.0 (matching M2D-L22 safety bound)
    nrms = np.linalg.norm(U_test, axis=1, keepdims=True)
    U_test = np.where(nrms > 2.0, U_test * (2.0 / np.maximum(nrms, 1e-12)), U_test)
    return U_test, {"orth_err": orth_err, "global_scale": float(scale), "singular_values_V": [1.0, 1.0, 1.0]}


def fit_ridge_simplex(Z_cal: np.ndarray, y_cal: np.ndarray, Z_test: np.ndarray, lam: float = 1.0) -> np.ndarray:
    Y_cal = V_SIMPLEX[y_cal]
    mu_z = Z_cal.mean(axis=0, keepdims=True)
    Zc = Z_cal - mu_z
    Zt = Z_test - mu_z
    W = np.linalg.solve(Zc.T @ Zc + lam * np.eye(Zc.shape[1]), Zc.T @ Y_cal)
    U_cal_raw = Zc @ W
    scale = 1.0 / max(float(np.sqrt(np.mean(np.sum(U_cal_raw ** 2, axis=1)))), 1e-12)
    U_test = scale * (Zt @ W)
    nrms = np.linalg.norm(U_test, axis=1, keepdims=True)
    return np.where(nrms > 2.0, U_test * (2.0 / np.maximum(nrms, 1e-12)), U_test)


def score_options_batched_tail(
    model,
    tokenizer,
    cut_layer: int,
    device,
    blind_user: str,
    options: list[str],
    atlas: dict,
    U_by_arm: dict[str, np.ndarray],
    alpha: float = 1.0,
    batch_size: int = 20,
) -> dict[str, np.ndarray]:
    """Score forced-choice continuation log-probs via audited M2D-L22 capture_tail_context + score_tail_fast_mps."""
    hdr_ids = tokenizer.encode(format_qa_header(blind_user), add_special_tokens=True)
    n_hdr = len(hdr_ids)
    n_opt = len(options)
    opt_data = []

    for opt_txt in options:
        full_ids, h_len = tokenize_with_qa_header(tokenizer, blind_user, opt_txt)
        assert h_len == n_hdr
        cont_ids = full_ids[n_hdr:]
        # Reference full-forward pass + exact tail context capture at fixed batch_size
        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            out = model(input_ids=inp, output_hidden_states=True)
        h_neu_cont_np = out.hidden_states[cut_layer][0, n_hdr:, :].float().cpu().numpy().astype(np.float64)
        M_routed = route_simplex_basis(atlas, h_neu_cont_np)  # (T_cont, D, 3)

        logits_ref = out.logits[0, n_hdr - 1 : -1, :].float()
        logp_ref = torch.log_softmax(logits_ref, dim=-1)
        tgt = torch.tensor(cont_ids, dtype=torch.long, device=device)
        lp_ref = float(logp_ref[torch.arange(len(cont_ids), device=device), tgt].mean().item())

        tail_ctx = capture_tail_context(model, full_ids, cut_layer, batch_size, device)
        lp_tail_zero = float(score_tail_fast_mps(model, tail_ctx, n_hdr, cut_layer, None, batch_size, device)[0])
        opt_data.append({
            "tail_ctx": tail_ctx,
            "M_routed": M_routed,  # (T_cont, D, 3)
            "lp_ref": lp_ref,
            "lp_tail_zero": lp_tail_zero,
        })

    max_parity = max(abs(od["lp_tail_zero"] - od["lp_ref"]) for od in opt_data)
    print(f"    [Tail Parity] max |tail_zero_delta - full_forward| = {max_parity:.2e}", flush=True)
    if max_parity > 5e-2:
        raise RuntimeError(f"Tail parity mismatch too large: {max_parity}")

    scores_by_arm: dict[str, np.ndarray] = {}
    for arm_name, U_mat in U_by_arm.items():
        n_test = U_mat.shape[0]
        sc = np.zeros((n_test, n_opt), dtype=np.float64)
        for oi, od in enumerate(opt_data):
            if arm_name == "unpatched":
                sc[:, oi] = od["lp_tail_zero"]
            else:
                # delta_tbd shape: (T_cont, N_test, D)
                delta_tbd = (alpha * np.einsum("nj,tdj->tnd", U_mat, od["M_routed"])).astype(np.float32)
                sc[:, oi] = score_tail_fast_mps(
                    model, od["tail_ctx"], n_hdr, cut_layer, delta_tbd, batch_size, device
                ).astype(np.float64)
        scores_by_arm[arm_name] = sc
    return scores_by_arm


def run_exploratory_freegen(
    model,
    tokenizer,
    cut_layer: int,
    device,
    atlas: dict,
    records: list[dict],
    test_idx: np.ndarray,
    U_live: np.ndarray,
    alpha: float = 1.0,
) -> list[dict]:
    """Exploratory qualitative blind free-generation check on 6 all_alpha + 6 all_beta unseen proteins."""
    hdr_ids = tokenizer.encode(format_qa_header(FREEGEN_USER), add_special_tokens=True)
    # Pick first 6 all_alpha and first 6 all_beta from TEST
    picks = []
    for cls in (0, 1):
        cls_pos = [ti for ti in range(len(test_idx)) if records[test_idx[ti]]["class_idx"] == cls][:6]
        picks.extend(cls_pos)

    # Mean simplex displacement matrix across atlas clauses for open-ended generation
    M_mean = atlas["M_arr"].mean(axis=0)  # (D, 3)

    def _gen_one(u_vec: np.ndarray | None) -> str:
        ids = list(hdr_ids)
        delta_t = None
        if u_vec is not None:
            d_np = alpha * (M_mean @ u_vec)
            delta_t = torch.from_numpy(d_np).to(device=device, dtype=next(model.parameters()).dtype)

        def _hook(_mod, _inp, out):
            if delta_t is None:
                return out
            if isinstance(out, tuple):
                h = out[0].clone()
                h[:, -1, :] += delta_t
                return (h,) + out[1:]
            h = out.clone()
            h[:, -1, :] += delta_t
            return h

        handle = model.model.layers[cut_layer - 1].register_forward_hook(_hook)
        try:
            for _ in range(26):
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                with torch.no_grad():
                    logits = model(input_ids=inp).logits[0, -1, :]
                nxt = int(torch.argmax(logits).item())
                ids.append(nxt)
                if nxt == tokenizer.eos_token_id:
                    break
        finally:
            handle.remove()
        return tokenizer.decode(ids[len(hdr_ids) :], skip_special_tokens=True).strip().replace("\n", " ")

    baseline_txt = _gen_one(None)
    samples = [{"pdb_id": "UNPATCHED", "true_class": "none", "text": baseline_txt}]
    for ti in picks:
        r = records[test_idx[ti]]
        txt = _gen_one(U_live[ti])
        samples.append({
            "pdb_id": r["pdb_id"],
            "bio_name": r["bio_name"],
            "true_class": r["class_key"],
            "superfamily": r["superfamily_name"],
            "text": txt,
        })
    return samples


def summarize_fc_arm(scores: np.ndarray, unp_scores: np.ndarray, y_true: np.ndarray, n_classes: int) -> dict:
    """Compute BOTH unadjusted raw_lp AND prior_cal (subtracting single blind prompt bias) accuracy + same_choice."""
    pred_raw = np.argmax(scores, axis=1)
    cal_scores = scores - unp_scores[0:1, :]
    pred_cal = np.argmax(cal_scores, axis=1)

    acc_raw_arr = (pred_raw == y_true).astype(np.float64)
    acc_cal_arr = (pred_cal == y_true).astype(np.float64)
    per_cls_cal = [float(np.mean(pred_cal[y_true == c] == c)) for c in range(n_classes)]
    per_cls_raw = [float(np.mean(pred_raw[y_true == c] == c)) for c in range(n_classes)]
    same_raw = float(np.max(np.bincount(pred_raw, minlength=n_classes)) / len(y_true))
    same_cal = float(np.max(np.bincount(pred_cal, minlength=n_classes)) / len(y_true))
    return {
        "raw_lp_acc": float(np.mean(acc_raw_arr)),
        "prior_cal_acc": float(np.mean(acc_cal_arr)),
        "raw_per_class": per_cls_raw,
        "cal_per_class": per_cls_cal,
        "raw_dominant_choice_frac": same_raw,
        "cal_dominant_choice_frac": same_cal,
        "_raw_arr": acc_raw_arr,
        "_cal_arr": acc_cal_arr,
    }


def run_part2_causal_steering(records: list[dict], bundle: dict, all_hidden: dict) -> dict:
    cal_idx = bundle["cal_idx"]
    test_idx = bundle["test_idx"]
    y_all = bundle["y_all"]
    y_cal = y_all[cal_idx]
    y_test = y_all[test_idx]
    clean_mask = np.array([bool(r["clean_name"]) for r in records], dtype=bool)
    cal_clean = np.array([i for i in range(len(cal_idx)) if clean_mask[cal_idx[i]]], dtype=int)

    Z_cal_live = bundle["Z_cal_live"].astype(np.float64)
    Z_test_live = bundle["Z_test_live"].astype(np.float64)
    Z_cal_set = bundle["Z_cal_settled"].astype(np.float64)
    Z_test_set = bundle["Z_test_settled"].astype(np.float64)
    Z_cal_stat = bundle["Z_cal_static"].astype(np.float64)
    Z_test_stat = bundle["Z_test_static"].astype(np.float64)
    Xb_cal = bundle["Xb_cal_u"].astype(np.float64)
    Xb_test = bundle["Xb_test_u"].astype(np.float64)
    Xa_cal = bundle["Xa_cal_u"].astype(np.float64)
    Xa_test = bundle["Xa_test_u"].astype(np.float64)

    # Pre-fit simplex maps (strictly on CAL -> TEST!)
    U_stief_live, stief_meta = fit_stiefel_simplex(Z_cal_live, y_cal, Z_test_live)
    U_stief_set, _ = fit_stiefel_simplex(Z_cal_set, y_cal, Z_test_set)
    U_stief_stat, _ = fit_stiefel_simplex(Z_cal_stat, y_cal, Z_test_stat)
    U_ridge_live = fit_ridge_simplex(Z_cal_live, y_cal, Z_test_live, lam=1.0)
    U_bulk, _ = fit_stiefel_simplex(Xb_cal, y_cal, Xb_test)
    U_aa, _ = fit_stiefel_simplex(Xa_cal, y_cal, Xa_test)

    # Shuffled-label Stiefel control (strictly on CAL)
    rng = np.random.default_rng(SEED + 99)
    y_cal_shuf = y_cal[rng.permutation(len(y_cal))]
    U_shuf, _ = fit_stiefel_simplex(Z_cal_live, y_cal_shuf, Z_test_live)

    # Wrong-fold cyclic swap control: rotate true-fold simplex coordinates cyclically 0->1->2->3->0
    # Using exact orthogonal cyclic permutation matrix on the 3D simplex!
    # V_SIMPLEX[(c+1)%4] = V_SIMPLEX[c] @ R_cyc  =>  R_cyc = 0.75 * V_SIMPLEX.T @ V_SIMPLEX[[1,2,3,0]]
    R_cyc = 0.75 * (V_SIMPLEX.T @ V_SIMPLEX[[1, 2, 3, 0]])
    U_swapped = U_stief_live @ R_cyc

    # Oracle ground-truth simplex vertices (ceiling)
    U_oracle = V_SIMPLEX[y_test]
    U_zero = np.zeros_like(U_oracle)

    out_part2: dict = {"stiefel_meta": stief_meta, "models": {}}

    for mk in CAUSAL_MODELS:
        mdl, tok, device = load_local_model(mk)
        cut_layer = depth_layer_map(LOCAL_MODELS[mk]["layers"])["L75"]
        print(f"\n[Part 2: {mk}] Building pure-English 4-class simplex atlas at L75 (layer {cut_layer})...", flush=True)
        atlas = build_fold_simplex_atlas(mdl, tok, cut_layer, device)
        print(f"  Atlas entries={atlas['n_entries']} | mean_rad={atlas['mean_rad']:.3f}", flush=True)

        # Build 100% ZERO-LABEL rigid Q* routed arm (ZeroNN(3D) -> LLM(BioName L75) -> English fold header frame!)
        H_bio_full = all_hidden[mk]["bioname__L75"].astype(np.float64)
        ch_zl = fit_rigid_procrustes(Z_cal_live[cal_clean], H_bio_full[cal_idx][cal_clean], d_proj=K_PRIMARY)
        # Reconstruct approximate LLM hidden vector in D-dim space via rigid Q* chart:
        # h_hat(z) = h_mu + (Zp @ R) @ Ph^T  (pure orthogonal lift — ZERO fold labels ever touched!)
        Z_cal_rot = ch_zl.transform_source(Z_cal_live)
        Z_test_rot = ch_zl.transform_source(Z_test_live)
        H_hat_cal = Z_cal_rot @ ch_zl.Ph.T
        H_hat_test = Z_test_rot @ ch_zl.Ph.T
        U_zl_cal = (H_hat_cal - H_hat_cal.mean(axis=0, keepdims=True)) @ atlas["B_hdr_pinv"].T
        rms_zl = float(np.sqrt(np.mean(np.sum(U_zl_cal ** 2, axis=1))))
        U_zl_test = ((H_hat_test - H_hat_cal.mean(axis=0, keepdims=True)) @ atlas["B_hdr_pinv"].T) / max(rms_zl, 1e-12)
        nrms = np.linalg.norm(U_zl_test, axis=1, keepdims=True)
        U_zl_test = np.where(nrms > 2.0, U_zl_test * (2.0 / np.maximum(nrms, 1e-12)), U_zl_test)

        U_by_arm = {
            "unpatched": U_zero,
            "ridge_W_live": U_ridge_live,
            "rigid_stiefel_live": U_stief_live,
            "rigid_stiefel_settled": U_stief_set,
            "rigid_stiefel_static": U_stief_stat,
            "rigid_Q_zero_label": U_zl_test,
            "bulk4d_stiefel": U_bulk,
            "aacomp20d_stiefel": U_aa,
            "swapped_fold_live": U_swapped,
            "shuf_stiefel_live": U_shuf,
            "oracle_4": U_oracle,
        }

        m_out: dict = {"cut_layer": cut_layer, "atlas_entries": atlas["n_entries"], "templates_4way": {}, "template_2way_poles": {}}

        # Score 4-way templates (T1, T2) on ALL 160 unseen-superfamily proteins
        pooled_raw: dict[str, list[np.ndarray]] = {a: [] for a in U_by_arm}
        pooled_cal: dict[str, list[np.ndarray]] = {a: [] for a in U_by_arm}

        for tname, opts in EVAL_TEMPLATES_4WAY.items():
            print(f"  [{mk}] Scoring blind 4-way template {tname} (160 unseen proteins x 11 arms)...", flush=True)
            sc_map = score_options_batched_tail(mdl, tok, cut_layer, device, EVAL_BLIND_USER, opts, atlas, U_by_arm, alpha=1.0)
            t_res = {}
            for arm_name, sc in sc_map.items():
                s = summarize_fc_arm(sc, sc_map["unpatched"], y_test, n_classes=4)
                pooled_raw[arm_name].append(s["_raw_arr"])
                pooled_cal[arm_name].append(s["_cal_arr"])
                t_res[arm_name] = {k: v for k, v in s.items() if not k.startswith("_")}
            m_out["templates_4way"][tname] = t_res

        # Pooled 4-way summary across T1 + T2 (320 blind judgments per arm!) with paired bootstrap tests
        pooled_summary = {}
        c_ids = np.arange(len(y_test))
        live_cal_mean = 0.5 * (pooled_cal["rigid_stiefel_live"][0] + pooled_cal["rigid_stiefel_live"][1])
        live_raw_mean = 0.5 * (pooled_raw["rigid_stiefel_live"][0] + pooled_raw["rigid_stiefel_live"][1])

        p_raw_list = []
        comp_keys = ["shuf_stiefel_live", "bulk4d_stiefel", "aacomp20d_stiefel", "swapped_fold_live", "rigid_stiefel_static"]
        comp_stats = {}
        for ck in comp_keys:
            other_cal = 0.5 * (pooled_cal[ck][0] + pooled_cal[ck][1])
            st = cluster_paired_test(live_cal_mean, other_cal, c_ids, seed=det_seed(mk, "fc4", ck))
            comp_stats[ck] = st
            p_raw_list.append(st["p_two_sided"])
        p_adj = holm_adjust(p_raw_list)
        for ck, pa in zip(comp_keys, p_adj):
            comp_stats[ck]["p_holm"] = float(pa)

        for arm_name in U_by_arm:
            rc = np.mean([np.mean(x) for x in pooled_raw[arm_name]])
            cc = np.mean([np.mean(x) for x in pooled_cal[arm_name]])
            pooled_summary[arm_name] = {
                "pooled_raw_lp_acc": float(rc),
                "pooled_prior_cal_acc": float(cc),
            }
        m_out["pooled_4way"] = {"arms": pooled_summary, "paired_stiefel_live_vs": comp_stats}

        # Score 2-way extreme-pole template (T3_poles) on the 80 all_alpha + all_beta unseen proteins!
        m01 = (y_test == 0) | (y_test == 1)
        y_01 = y_test[m01]
        U_01 = {a: U_mat[m01] for a, U_mat in U_by_arm.items()}
        # For swapped_fold_live on 2-way poles, flip sign (-U_stief_live) so alpha <-> beta directly!
        U_01["swapped_fold_live"] = -U_stief_live[m01]
        print(f"  [{mk}] Scoring blind 2-way extreme-pole template T3_poles (80 unseen a/b proteins x 11 arms)...", flush=True)
        sc_01 = score_options_batched_tail(
            mdl, tok, cut_layer, device, EVAL_BLIND_USER, EVAL_TEMPLATE_2WAY_POLES["T3_poles"], atlas, U_01, alpha=1.0
        )
        t3_res = {}
        t3_cal_arrs = {}
        for arm_name, sc in sc_01.items():
            s = summarize_fc_arm(sc, sc_01["unpatched"], y_01, n_classes=2)
            t3_cal_arrs[arm_name] = s["_cal_arr"]
            t3_res[arm_name] = {k: v for k, v in s.items() if not k.startswith("_")}
        m_out["template_2way_poles"] = {
            "arms": t3_res,
            "paired_stiefel_live_vs_shuf": cluster_paired_test(t3_cal_arrs["rigid_stiefel_live"], t3_cal_arrs["shuf_stiefel_live"], np.arange(len(y_01)), seed=det_seed(mk, "t3_shuf")),
            "paired_stiefel_live_vs_bulk4d": cluster_paired_test(t3_cal_arrs["rigid_stiefel_live"], t3_cal_arrs["bulk4d_stiefel"], np.arange(len(y_01)), seed=det_seed(mk, "t3_bulk")),
            "paired_stiefel_live_vs_swapped": cluster_paired_test(t3_cal_arrs["rigid_stiefel_live"], t3_cal_arrs["swapped_fold_live"], np.arange(len(y_01)), seed=det_seed(mk, "t3_swap")),
        }

        print(f"\n=== [{mk}] BLIND CAUSAL 3D FOLD STEERING (NO NAME, NO PDB ID, NO SEQUENCE!) ===", flush=True)
        for arm_name in U_by_arm:
            p4 = pooled_summary[arm_name]
            p2 = t3_res[arm_name]
            print(
                f"  {arm_name:22s} | 4-way(chance 25%): cal={100*p4['pooled_prior_cal_acc']:5.1f}% raw={100*p4['pooled_raw_lp_acc']:5.1f}% | "
                f"2-way poles(chance 50%): cal={100*p2['prior_cal_acc']:5.1f}% raw={100*p2['raw_lp_acc']:5.1f}%",
                flush=True,
            )

        # Exploratory blind free-text generation check (6 all_alpha + 6 all_beta unseen proteins)
        print(f"  [{mk}] Running exploratory blind free-text generation sample (12 unseen proteins)...", flush=True)
        fg = run_exploratory_freegen(mdl, tok, cut_layer, device, atlas, records, test_idx, U_stief_live, alpha=1.0)
        m_out["exploratory_blind_freegen"] = fg
        for row in fg[:7]:
            print(f"    [{row['true_class']:9s}] {row['pdb_id']}: {row['text'][:115]}", flush=True)
        for row in fg[7:]:
            print(f"    [{row['true_class']:9s}] {row['pdb_id']}: {row['text'][:115]}", flush=True)

        out_part2["models"][mk] = m_out
        del mdl
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    return out_part2


def main() -> None:
    t0 = time.time()
    records = json.loads((OUT_DIR / "cohort_metadata.json").read_text())
    bundle = dict(np.load(OUT_DIR / "protein_sphere_bundle.npz"))

    print("=== STAGE 2 PART 1: 4-FAMILY RIGID ORTHOGONAL ROTATION (Q* in O(k)) & HUB ===", flush=True)
    part1_res, all_hidden = run_part1_rigid_and_hub(records, bundle)
    (OUT_DIR / "stage2_part1_rigid_hub.json").write_text(json.dumps(part1_res, indent=2))

    print("\n=== STAGE 2 PART 2: BLIND CAUSAL 3D FOLD STEERING (OLMo-2-7B & Qwen2.5-7B) ===", flush=True)
    part2_res = run_part2_causal_steering(records, bundle, all_hidden)
    (OUT_DIR / "stage2_part2_causal_steering.json").write_text(json.dumps(part2_res, indent=2))

    print(f"\n[Done] Stage 2 finished in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
