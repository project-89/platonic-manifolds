"""M2D-L22 Part 1: Strict Rigid Orthogonal Rotation (Q* in O(k)) & Multi-Model
Platonic Hub Overlap Between the 50,000-Molecule ZeroNN Sphere and 4 Independent
Frozen 7B-8B Foundation Models (OLMo-2-7B, Qwen2.5-7B, Llama-3.1-8B, Mistral-7B-v0.3).

Zero neural-network training. Zero stretching or shearing (all singular values of Q* == 1.0).
Zero chemistry labels used to orient Q*.

Tests:
  1. Depth emergence (L0 bag-of-tokens control -> 25% -> 50% -> 75% -> 100%) on raw SMILES
     prompts (no molecule names, no property words).
  2. Strict out-of-sample rigid Procrustes alignment (Q* in O(k), k in {4,8,16,32,64},
     primary k=16): cosine similarity, Recall@1/@5/@10, MRR, k-NN@10 overlap, intrinsic
     zero-mapping Linear CKA & Spearman RSA, vs. random orthogonal Q_rand & shuffled pairing.
  3. Zero-label semantic transfer: linear probe fit strictly on LLM(CAL) -> y_cal, evaluated
     on rigidly rotated ZeroNN(TEST) = Q* z_test (Q* never saw a single chemistry label!).
  4. Living (dK/dt != 0) vs. Settled Fixed-Q vs. Static (dK/dt = 0) vs. 15D descriptors,
     with paired bootstrap 95% CIs and Holm-Bonferroni p-values.
  5. Identical-formula structural twins (300 CAL pairs -> 300 TEST pairs, zero scaffold
     overlap, identical formula/TPSA/LogP): molecule-level AND pure within-pair isomer
     displacement (Delta z vs Delta h), eliminating element-counting shortcuts.
  6. Multi-model Platonic Hub & transitive composition (Lean: cross_modal_procrustes_compose):
     compare direct rigid LLM_A -> LLM_B against ZeroNN-hub composed LLM_A -> ZeroNN -> LLM_B
     across all 6 pairs of independent foundation models.
"""
from __future__ import annotations

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zero_nn.nematic_lohe import row_l2_normalize
from zero_nn.procrustes import (
    ProcrustesChart,
    cluster_paired_test,
    fit_rigid_procrustes,
    holm_adjust,
    linear_cka,
    pairwise_rsa_spearman,
)

SEED = 20261227
K_SWEEP = (4, 8, 16, 32, 64)
K_PRIMARY = 16
BROAD_AXES = ("arom", "pol", "nitro", "hal")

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


def det_seed(*parts: object) -> int:
    key = ":".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(sha256(key).digest()[:4], "little")


def depth_layer_map(n_layers: int) -> dict[str, int]:
    return {
        "L25": round(0.25 * n_layers),
        "L50": round(0.50 * n_layers),
        "L75": round(0.75 * n_layers),
        "L100": n_layers,
    }


def make_smiles_prompt(smiles: str) -> str:
    return f"Molecule SMILES: {smiles}\nChemical properties:"


def extract_model_hidden(
    model_key: str,
    smiles_by_split: dict[str, list[str]],
    cache_path: Path,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    if cache_path.exists():
        print(f"[{model_key}] Loading cached hidden states from {cache_path}", flush=True)
        return dict(np.load(cache_path))

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = LOCAL_MODELS[model_key]
    snap = Path(spec["snapshot"])
    if not snap.exists():
        raise FileNotFoundError(f"Missing local snapshot for {model_key}: {snap}")

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type in ("mps", "cuda") else torch.float32
    t0 = time.time()
    print(f"[{model_key}] Loading {spec['repo']} on {device} ({dtype})...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(str(snap), local_files_only=True, dtype=dtype).to(device)
    mdl.eval()
    print(f"[{model_key}] Loaded in {time.time()-t0:.1f}s", flush=True)

    lmap = depth_layer_map(spec["layers"])

    # Mandatory padded-vs-unpadded equivalence self-test before extraction
    test_prompts = [make_smiles_prompt(smiles_by_split["broad_cal"][0]), make_smiles_prompt(smiles_by_split["broad_cal"][1])]
    enc_b = tok(test_prompts, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        out_b = mdl(**enc_b, output_hidden_states=True)
    last_b = enc_b["attention_mask"].sum(dim=1) - 1
    hb0 = out_b.hidden_states[lmap["L75"]][0, last_b[0], :].float().cpu().numpy()
    enc_s = tok([test_prompts[0]], return_tensors="pt").to(device)
    with torch.no_grad():
        out_s = mdl(**enc_s, output_hidden_states=True)
    hs0 = out_s.hidden_states[lmap["L75"]][0, -1, :].float().cpu().numpy()
    rel_pad_err = float(np.linalg.norm(hb0 - hs0) / max(np.linalg.norm(hs0), 1e-12))
    print(f"[{model_key}] Padded-vs-unpadded L75 rel_err = {rel_pad_err:.2e}", flush=True)
    if rel_pad_err > 5e-2:
        raise RuntimeError(f"[{model_key}] Padded-vs-unpadded mismatch too large: {rel_pad_err}")

    out_arrays: dict[str, np.ndarray] = {}
    for split_name, smi_list in smiles_by_split.items():
        ts = time.time()
        prompts = [make_smiles_prompt(s) for s in smi_list]
        n = len(prompts)
        buckets: dict[str, list[np.ndarray]] = {k: [] for k in ("L0_mean", "L25", "L50", "L75", "L100")}

        for i in range(0, n, batch_size):
            batch_p = prompts[i : i + batch_size]
            enc = tok(batch_p, return_tensors="pt", padding=True).to(device)
            mask = enc["attention_mask"]
            last_idx = mask.sum(dim=1) - 1
            b_idx = torch.arange(len(batch_p), device=device)

            with torch.no_grad():
                out = mdl(**enc, output_hidden_states=True)

            # L0 bag-of-tokens control: exact mean of input embeddings over real prompt tokens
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
            if not np.all(np.isfinite(arr)):
                raise RuntimeError(f"[{model_key}] Non-finite hidden states in {split_name}/{dtag}")
            out_arrays[f"{split_name}__{dtag}"] = arr
        print(f"  [{model_key}] Extracted {split_name} (n={n}) in {time.time()-ts:.1f}s", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **out_arrays)
    print(f"[{model_key}] Saved hidden cache -> {cache_path} ({cache_path.stat().st_size/1e6:.1f} MB)", flush=True)

    del mdl, tok
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()
    return out_arrays


def random_orthogonal(k: int, rng: np.random.Generator) -> np.ndarray:
    M = rng.standard_normal((k, k))
    Q, R = np.linalg.qr(M)
    d = np.sign(np.diag(R))
    d[d == 0.0] = 1.0
    return Q * d[None, :]


def eval_procrustes_pair(
    Z_cal: np.ndarray,
    H_cal: np.ndarray,
    Z_test: np.ndarray,
    H_test: np.ndarray,
    k: int,
    seed: int,
    y_cal: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
) -> tuple[dict, ProcrustesChart, np.ndarray]:
    """Strict train-only rigid Procrustes evaluation (all singular values == 1.0)."""
    chart = fit_rigid_procrustes(Z_cal, H_cal, d_proj=k)
    d_eff = chart.R.shape[0]
    orth_err = float(np.linalg.norm(chart.R.T @ chart.R - np.eye(d_eff), "fro"))
    svals = np.linalg.svd(chart.R, compute_uv=False)
    if orth_err > 1e-10:
        raise RuntimeError(f"Non-orthogonal Procrustes matrix: err={orth_err}")

    Zp_te = chart.transform_source(Z_test)   # (N, d_eff) unit vectors rigidly rotated into H frame
    Hp_te = chart.project_target(H_test)     # (N, d_eff) unit vectors in H frame

    # Per-item cosine similarity
    cos_vec = np.sum(Zp_te * Hp_te, axis=1)

    # Exact molecule retrieval via cosine similarity matrix S[i, j] = <Q* z_i, h_j>
    S = Zp_te @ Hp_te.T
    ranks = np.sum(S > np.diag(S)[:, None], axis=1) + 1  # 1-indexed rank (ties optimistic? check strict >=)
    # Use conservative tie-breaking: rank = 1 + count(j != i: S[i,j] >= S[i,i])
    diag_s = np.diag(S)[:, None]
    ranks_cons = 1 + np.sum(S >= diag_s, axis=1) - 1  # subtract self
    r1 = float(np.mean(ranks_cons == 1))
    r5 = float(np.mean(ranks_cons <= 5))
    r10 = float(np.mean(ranks_cons <= 10))
    mrr = float(np.mean(1.0 / ranks_cons))

    # k-NN@10 intrinsic neighborhood overlap (independent of Q*!)
    Gz = row_l2_normalize(Z_test - chart.z_mu)
    Gz_mat = Gz @ Gz.T
    Gh = row_l2_normalize(H_test - chart.h_mu)
    Gh_mat = Gh @ Gh.T
    np.fill_diagonal(Gz_mat, -2.0)
    np.fill_diagonal(Gh_mat, -2.0)
    nn_z = np.argsort(-Gz_mat, axis=1)[:, :10]
    nn_h = np.argsort(-Gh_mat, axis=1)[:, :10]
    knn_ov = float(np.mean([len(set(nn_z[i]).intersection(nn_h[i])) / 10.0 for i in range(len(Z_test))]))

    # Intrinsic zero-mapping CKA & Spearman RSA on full test representations
    cka_full = linear_cka(Z_test, H_test)
    rsa_full = pairwise_rsa_spearman(Z_test - chart.z_mu, (H_test - chart.h_mu) @ (H_test - chart.h_mu).T)
    # Exact unit-sphere Gram RSA (both centered on CAL mean!)
    Gh_u = row_l2_normalize(H_test - chart.h_mu)
    rsa_unit = pairwise_rsa_spearman(Z_test - chart.z_mu, Gh_u @ Gh_u.T)
    cka_sub = linear_cka(Zp_te, Hp_te)

    # Controls: Random Haar orthogonal Q_rand (20 draws) + Shuffled-pairing Procrustes Q_shuf (10 draws)
    rng = np.random.default_rng(seed)
    Zp_raw_te = row_l2_normalize((Z_test.astype(np.float64) - chart.z_mu) @ chart.Pz)
    rand_cos = []
    for _ in range(20):
        Qr = random_orthogonal(d_eff, rng)
        rand_cos.append(float(np.mean(np.sum((Zp_raw_te @ Qr) * Hp_te, axis=1))))

    shuf_cos = []
    shuf_r10 = []
    Zp_cal_raw = row_l2_normalize((Z_cal.astype(np.float64) - chart.z_mu) @ chart.Pz)
    Hp_cal_raw = row_l2_normalize((H_cal.astype(np.float64) - chart.h_mu) @ chart.Ph)
    for _ in range(10):
        perm = rng.permutation(len(Z_cal))
        Rs, _ = orthogonal_procrustes(Zp_cal_raw[perm], Hp_cal_raw)
        Zs_te = row_l2_normalize(Zp_raw_te @ Rs)
        shuf_cos.append(float(np.mean(np.sum(Zs_te * Hp_te, axis=1))))
        Ss = Zs_te @ Hp_te.T
        rk = 1 + np.sum(Ss >= np.diag(Ss)[:, None], axis=1) - 1
        shuf_r10.append(float(np.mean(rk <= 10)))

    # Zero-Label Semantic Transfer (if binary labels y_cal/y_test provided):
    # Fit a ridge probe PURELY inside H_cal's k-dim chart -> y_cal, freeze it,
    # and evaluate on: (a) true LLM H_test (ceiling), (b) rigidly rotated ZeroNN Q* z_test (ZERO labels in Q*!),
    # (c) shuffled-pairing Q_shuf z_test!
    sem_transfer = None
    if y_cal is not None and y_test is not None:
        Hp_cal = chart.project_target(H_cal)
        lam = 1e-2 * float(np.trace(Hp_cal.T @ Hp_cal)) / d_eff
        A = Hp_cal.T @ Hp_cal + lam * np.eye(d_eff)
        Y_pm1 = 2.0 * y_cal.astype(np.float64) - 1.0
        W_h = np.linalg.solve(A, Hp_cal.T @ Y_pm1)  # (d_eff, n_axes)

        pred_llm = (Hp_te @ W_h > 0.0).astype(np.int32)
        pred_rot = (Zp_te @ W_h > 0.0).astype(np.int32)

        # Also compare against unconstrained ridge Z_cal -> H_cal (d_eff dim) evaluated through the SAME frozen probe!
        Zc_c = Z_cal.astype(np.float64) - chart.z_mu
        Zt_c = Z_test.astype(np.float64) - chart.z_mu
        lam_z = 0.05 * float(np.trace(Zc_c.T @ Zc_c)) / Zc_c.shape[1]
        W_z2h = np.linalg.solve(Zc_c.T @ Zc_c + lam_z * np.eye(Zc_c.shape[1]), Zc_c.T @ Hp_cal)
        Z_ridge_h = row_l2_normalize(Zt_c @ W_z2h)
        pred_ridge_z2h = (Z_ridge_h @ W_h > 0.0).astype(np.int32)
        ridge_cos = float(np.mean(np.sum(Z_ridge_h * Hp_te, axis=1)))

        # Shuffled Q* through same probe
        perm0 = rng.permutation(len(Z_cal))
        Rs0, _ = orthogonal_procrustes(Zp_cal_raw[perm0], Hp_cal_raw)
        pred_shuf = (row_l2_normalize(Zp_raw_te @ Rs0) @ W_h > 0.0).astype(np.int32)

        n_ax = y_test.shape[1]
        ax_names = BROAD_AXES[:n_ax] if n_ax == 4 else tuple(f"ax{j}" for j in range(n_ax))
        sem_transfer = {
            "llm_ceiling_per_axis": {ax_names[j]: float(np.mean(pred_llm[:, j] == y_test[:, j])) for j in range(n_ax)},
            "llm_ceiling_joint": float(np.mean(np.all(pred_llm == y_test, axis=1))),
            "rigid_Q_per_axis": {ax_names[j]: float(np.mean(pred_rot[:, j] == y_test[:, j])) for j in range(n_ax)},
            "rigid_Q_mean_axis": float(np.mean(pred_rot == y_test)),
            "rigid_Q_joint": float(np.mean(np.all(pred_rot == y_test, axis=1))),
            "ridge_z2h_per_axis": {ax_names[j]: float(np.mean(pred_ridge_z2h[:, j] == y_test[:, j])) for j in range(n_ax)},
            "ridge_z2h_mean_axis": float(np.mean(pred_ridge_z2h == y_test)),
            "ridge_z2h_joint": float(np.mean(np.all(pred_ridge_z2h == y_test, axis=1))),
            "ridge_z2h_cos": ridge_cos,
            "shuf_Q_mean_axis": float(np.mean(pred_shuf == y_test)),
            "shuf_Q_joint": float(np.mean(np.all(pred_shuf == y_test, axis=1))),
        }

    res = {
        "k": int(d_eff),
        "orthogonality_fro_err": orth_err,
        "sval_min": float(svals.min()),
        "sval_max": float(svals.max()),
        "rigid_cos_mean": float(np.mean(cos_vec)),
        "rigid_cos_std": float(np.std(cos_vec)),
        "rand_Q_cos_mean": float(np.mean(rand_cos)),
        "shuf_Q_cos_mean": float(np.mean(shuf_cos)),
        "shuf_Q_r10_mean": float(np.mean(shuf_r10)),
        "recall_at_1": r1,
        "recall_at_5": r5,
        "recall_at_10": r10,
        "mrr": mrr,
        "knn10_overlap": knn_ov,
        "linear_cka_full": float(cka_full),
        "linear_cka_sub": float(cka_sub),
        "spearman_rsa_unit": float(rsa_unit),
        "zero_label_semantic_transfer": sem_transfer,
    }
    return res, chart, cos_vec


def main() -> None:
    ap = argparse.ArgumentParser(description="M2D-L22 Part 1: Rigid Orthogonal Rotation Q* & Multi-Model Overlap")
    ap.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path("/Volumes/WOVEN/platonic-manifolds-cache/m2d_l21_20261225/bundle"),
    )
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("/Volumes/WOVEN/platonic-manifolds-cache/m2d_l22_20261226"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "molecular_2d_rigid_rotation",
    )
    ap.add_argument("--models", nargs="+", default=["olmo7", "qwen7", "llama8", "mistral7"])
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    coh = json.loads((args.bundle_dir / "l21_cohort.json").read_text())
    npz = np.load(args.bundle_dir / "molecular_l21.npz")

    smiles_by_split = {
        "broad_cal": [m["smiles"] for m in coh["broad_cal"]],
        "broad_test": [m["smiles"] for m in coh["broad_test"]],
        "l20_cal": [s for p in coh["l20_cal_pairs"] for s in p["smiles"]],
        "l20_test": [s for p in coh["l20_test_pairs"] for s in p["smiles"]],
    }
    y_broad_cal = npz["broad_cal_y"].astype(np.int32)
    y_broad_test = npz["broad_test_y"].astype(np.int32)

    # Extract / load hidden states for all requested models
    hidden_by_model: dict[str, dict[str, np.ndarray]] = {}
    for mk in args.models:
        hidden_by_model[mk] = extract_model_hidden(
            mk, smiles_by_split, args.cache_dir / f"hidden_{mk}.npz", batch_size=args.batch_size
        )

    print("\n=== Running Strict Rigid Orthogonal Procrustes Analysis (Q* in O(k)) ===", flush=True)
    summary: dict = {
        "experiment": "M2D-L22-Part1",
        "evidence_tier": "PRELIMINARY / EXPLORATORY",
        "seed": SEED,
        "k_primary": K_PRIMARY,
        "k_sweep": list(K_SWEEP),
        "models": {mk: {"repo": LOCAL_MODELS[mk]["repo"], "layers": LOCAL_MODELS[mk]["layers"], "depth_map": depth_layer_map(LOCAL_MODELS[mk]["layers"])} for mk in args.models},
        "broad_depth_sweep": {},
        "broad_manifold_comparison_L75": {},
        "broad_k_sweep_L75": {},
        "twins_L75": {},
        "platonic_hub_L75": {},
    }

    # ------------------------------------------------------------------
    # 1. Broad 400 CAL -> 400 TEST: Depth sweep (L0_mean -> L25 -> L50 -> L75 -> L100)
    # ------------------------------------------------------------------
    Z_bc_live = npz["broad_cal_live"].astype(np.float64)
    Z_bt_live = npz["broad_test_live"].astype(np.float64)
    clusters_broad = np.arange(len(Z_bt_live), dtype=np.int64)

    charts_z2m_L75: dict[str, ProcrustesChart] = {}
    for mk in args.models:
        summary["broad_depth_sweep"][mk] = {}
        cos_by_depth: dict[str, np.ndarray] = {}
        for dtag in ("L0_mean", "L25", "L50", "L75", "L100"):
            Hc = hidden_by_model[mk][f"broad_cal__{dtag}"].astype(np.float64)
            Ht = hidden_by_model[mk][f"broad_test__{dtag}"].astype(np.float64)
            res, chart, cvec = eval_procrustes_pair(
                Z_bc_live, Hc, Z_bt_live, Ht, K_PRIMARY, det_seed(SEED, "depth", mk, dtag),
                y_cal=y_broad_cal, y_test=y_broad_test,
            )
            summary["broad_depth_sweep"][mk][dtag] = res
            cos_by_depth[dtag] = cvec
            if dtag == "L75":
                charts_z2m_L75[mk] = chart

        # Paired test: L75 vs L0_mean (deep emergent geometry above bag-of-tokens!)
        summary["broad_depth_sweep"][mk]["L75_vs_L0_paired"] = cluster_paired_test(
            cos_by_depth["L75"], cos_by_depth["L0_mean"], clusters_broad, n_boot=5000, seed=SEED + 11
        )
        print(
            f"[Broad Depth] {mk:8s} | L0_mean cos={summary['broad_depth_sweep'][mk]['L0_mean']['rigid_cos_mean']:.3f} "
            f"(R@10={summary['broad_depth_sweep'][mk]['L0_mean']['recall_at_10']:.1%}) -> "
            f"L75 cos={summary['broad_depth_sweep'][mk]['L75']['rigid_cos_mean']:.3f} "
            f"(R@10={summary['broad_depth_sweep'][mk]['L75']['recall_at_10']:.1%}, "
            f"CKA={summary['broad_depth_sweep'][mk]['L75']['linear_cka_full']:.3f}, "
            f"RSA={summary['broad_depth_sweep'][mk]['L75']['spearman_rsa_unit']:.3f}, "
            f"ZeroLabel16={summary['broad_depth_sweep'][mk]['L75']['zero_label_semantic_transfer']['rigid_Q_joint']:.1%})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 2. Broad L75: Living vs Settled-FixedQ vs Static vs Desc15D + k-sweep
    # ------------------------------------------------------------------
    man_specs = [
        ("live", npz["broad_cal_live"], npz["broad_test_live"]),
        ("settled_fixedq", npz["broad_cal_settled_fixedq"], npz["broad_test_settled_fixedq"]),
        ("static", npz["broad_cal_static"], npz["broad_test_static"]),
        ("desc15d", npz["broad_cal_desc15d"], npz["broad_test_desc15d"]),
    ]
    for mk in args.models:
        Hc = hidden_by_model[mk]["broad_cal__L75"].astype(np.float64)
        Ht = hidden_by_model[mk]["broad_test__L75"].astype(np.float64)
        summary["broad_manifold_comparison_L75"][mk] = {}
        cos_by_man: dict[str, np.ndarray] = {}
        for mname, Zc, Zt in man_specs:
            k_use = min(K_PRIMARY, Zc.shape[1])
            res, _, cvec = eval_procrustes_pair(
                Zc.astype(np.float64), Hc, Zt.astype(np.float64), Ht, k_use,
                det_seed(SEED, "man", mk, mname), y_cal=y_broad_cal, y_test=y_broad_test,
            )
            summary["broad_manifold_comparison_L75"][mk][mname] = res
            cos_by_man[mname] = cvec

        summary["broad_manifold_comparison_L75"][mk]["live_vs_static_paired"] = cluster_paired_test(
            cos_by_man["live"], cos_by_man["static"], clusters_broad, n_boot=5000, seed=SEED + 22
        )
        summary["broad_manifold_comparison_L75"][mk]["live_vs_desc15d_paired"] = cluster_paired_test(
            cos_by_man["live"], cos_by_man["desc15d"], clusters_broad, n_boot=5000, seed=SEED + 23
        )

        # k-sweep on live manifold at L75
        summary["broad_k_sweep_L75"][mk] = {}
        for kv in K_SWEEP:
            res_k, _, _ = eval_procrustes_pair(
                Z_bc_live, Hc, Z_bt_live, Ht, kv, det_seed(SEED, "ksweep", mk, kv),
                y_cal=y_broad_cal, y_test=y_broad_test,
            )
            summary["broad_k_sweep_L75"][mk][f"k{kv}"] = res_k

    # ------------------------------------------------------------------
    # 3. Identical-Formula Structural Twins (300 CAL pairs -> 300 TEST pairs)
    #    BOTH molecule-level (600->600) AND pure within-pair isomer delta (300->300)!
    #    Apply deterministic balanced 50/50 pair sign flips identically to Z & H
    #    so pair ordering (low_pos -> high_pos) creates ZERO global-mean bias!
    # ------------------------------------------------------------------
    Z_tc_live = npz["l20_cal_live"].astype(np.float64)
    Z_tt_live = npz["l20_test_live"].astype(np.float64)
    Z_tc_stat = npz["l20_cal_static"].astype(np.float64)
    Z_tt_stat = npz["l20_test_static"].astype(np.float64)
    rng_pf = np.random.default_rng(det_seed(SEED, "twin_pair_flips"))
    flip_cal = rng_pf.choice(np.array([-1.0, 1.0]), size=len(Z_tc_live) // 2)[:, None]
    flip_test = rng_pf.choice(np.array([-1.0, 1.0]), size=len(Z_tt_live) // 2)[:, None]

    # Pure within-pair isomer displacement vectors (element counts identically 0!)
    dZ_c_live = row_l2_normalize((Z_tc_live[1::2] - Z_tc_live[0::2]) * flip_cal)
    dZ_t_live = row_l2_normalize((Z_tt_live[1::2] - Z_tt_live[0::2]) * flip_test)
    dZ_c_stat = row_l2_normalize((Z_tc_stat[1::2] - Z_tc_stat[0::2]) * flip_cal)
    dZ_t_stat = row_l2_normalize((Z_tt_stat[1::2] - Z_tt_stat[0::2]) * flip_test)
    pair_clusters = np.arange(len(dZ_t_live), dtype=np.int64)

    for mk in args.models:
        Hc75 = hidden_by_model[mk]["l20_cal__L75"].astype(np.float64)
        Ht75 = hidden_by_model[mk]["l20_test__L75"].astype(np.float64)
        Hc0 = hidden_by_model[mk]["l20_cal__L0_mean"].astype(np.float64)
        Ht0 = hidden_by_model[mk]["l20_test__L0_mean"].astype(np.float64)

        dHc75 = row_l2_normalize((Hc75[1::2] - Hc75[0::2]) * flip_cal)
        dHt75 = row_l2_normalize((Ht75[1::2] - Ht75[0::2]) * flip_test)
        dHc0 = row_l2_normalize((Hc0[1::2] - Hc0[0::2]) * flip_cal)
        dHt0 = row_l2_normalize((Ht0[1::2] - Ht0[0::2]) * flip_test)

        mol_res, _, _ = eval_procrustes_pair(Z_tc_live, Hc75, Z_tt_live, Ht75, K_PRIMARY, det_seed(SEED, "tmol", mk))
        del_live_75, _, c_dl75 = eval_procrustes_pair(dZ_c_live, dHc75, dZ_t_live, dHt75, K_PRIMARY, det_seed(SEED, "tdel_l75", mk))
        del_stat_75, _, c_ds75 = eval_procrustes_pair(dZ_c_stat, dHc75, dZ_t_stat, dHt75, K_PRIMARY, det_seed(SEED, "tdel_s75", mk))
        del_live_0, _, c_dl0 = eval_procrustes_pair(dZ_c_live, dHc0, dZ_t_live, dHt0, K_PRIMARY, det_seed(SEED, "tdel_l0", mk))

        # Also sign-match twin discrimination: does <Q* dZ_p, dH_p> > 0 (correct isomer orientation)?
        pair_sign_acc_75 = float(np.mean(c_dl75 > 0.0))
        pair_sign_acc_0 = float(np.mean(c_dl0 > 0.0))

        summary["twins_L75"][mk] = {
            "molecule_level_600": mol_res,
            "within_pair_delta_live_L75": {**del_live_75, "pair_orientation_acc": pair_sign_acc_75},
            "within_pair_delta_static_L75": del_stat_75,
            "within_pair_delta_live_L0_mean": {**del_live_0, "pair_orientation_acc": pair_sign_acc_0},
            "delta_L75_vs_L0_paired": cluster_paired_test(c_dl75, c_dl0, pair_clusters, n_boot=5000, seed=SEED + 77),
            "delta_live_vs_static_paired": cluster_paired_test(c_dl75, c_ds75, pair_clusters, n_boot=5000, seed=SEED + 78),
        }
        print(
            f"[Twins Delta] {mk:8s} | L0_mean orient={pair_sign_acc_0:.1%} (cos={del_live_0['rigid_cos_mean']:.3f}) -> "
            f"L75 orient={pair_sign_acc_75:.1%} (cos={del_live_75['rigid_cos_mean']:.3f}, R@10={del_live_75['recall_at_10']:.1%}, "
            f"RSA={del_live_75['spearman_rsa_unit']:.3f}) | Mol600 cos={mol_res['rigid_cos_mean']:.3f} R@10={mol_res['recall_at_10']:.1%}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 4. Multi-Model Platonic Hub & Lean-Proven Transitive Composition
    #    Direct LLM_A -> LLM_B vs. ZeroNN-Hub Composed LLM_A -> ZeroNN -> LLM_B
    # ------------------------------------------------------------------
    mkeys = list(args.models)
    for i in range(len(mkeys)):
        for j in range(i + 1, len(mkeys)):
            ma, mb = mkeys[i], mkeys[j]
            Ha_c = hidden_by_model[ma]["broad_cal__L75"].astype(np.float64)
            Ha_t = hidden_by_model[ma]["broad_test__L75"].astype(np.float64)
            Hb_c = hidden_by_model[mb]["broad_cal__L75"].astype(np.float64)
            Hb_t = hidden_by_model[mb]["broad_test__L75"].astype(np.float64)

            direct_res, chart_ab, c_dir = eval_procrustes_pair(
                Ha_c, Hb_c, Ha_t, Hb_t, K_PRIMARY, det_seed(SEED, "hub", ma, mb),
                y_cal=y_broad_cal, y_test=y_broad_test,
            )

            # ZeroNN-Hub composed rigid rotation: Ha -> (R_a^T) -> Z -> (R_b) -> Hb
            # Strictly orthogonal! Q_hub = R_a^T @ R_b in O(k) because R_a maps Z -> Ha and R_b maps Z -> Hb!
            ca = charts_z2m_L75[ma]
            cb = charts_z2m_L75[mb]
            Q_hub = ca.R.T @ cb.R  # exact orthogonal composition in O(k)!
            hub_orth_err = float(np.linalg.norm(Q_hub.T @ Q_hub - np.eye(K_PRIMARY), "fro"))
            Ha_p = ca.project_target(Ha_t)
            Hb_p = cb.project_target(Hb_t)
            Ha_via_hub = row_l2_normalize(Ha_p @ Q_hub)
            c_hub = np.sum(Ha_via_hub * Hb_p, axis=1)
            S_hub = Ha_via_hub @ Hb_p.T
            rk_hub = 1 + np.sum(S_hub >= np.diag(S_hub)[:, None], axis=1) - 1

            summary["platonic_hub_L75"][f"{ma}__to__{mb}"] = {
                "direct_rigid_Q": direct_res,
                "hub_composed_Q": {
                    "orthogonality_fro_err": hub_orth_err,
                    "rigid_cos_mean": float(np.mean(c_hub)),
                    "recall_at_1": float(np.mean(rk_hub == 1)),
                    "recall_at_5": float(np.mean(rk_hub <= 5)),
                    "recall_at_10": float(np.mean(rk_hub <= 10)),
                    "mrr": float(np.mean(1.0 / rk_hub)),
                    "fraction_of_direct_cos": float(np.mean(c_hub) / max(direct_res["rigid_cos_mean"], 1e-12)),
                },
            }
            print(
                f"[Platonic Hub] {ma:8s} <-> {mb:8s} | Direct Q* cos={direct_res['rigid_cos_mean']:.3f} "
                f"(R@1={direct_res['recall_at_1']:.1%}, R@10={direct_res['recall_at_10']:.1%}, CKA={direct_res['linear_cka_full']:.3f}) | "
                f"Via-ZeroNN-Hub Q_hub cos={float(np.mean(c_hub)):.3f} "
                f"(R@1={float(np.mean(rk_hub == 1)):.1%}, R@10={float(np.mean(rk_hub <= 10)):.1%}, "
                f"{100.0 * float(np.mean(c_hub)) / max(direct_res['rigid_cos_mean'], 1e-12):.1f}% of direct!)",
                flush=True,
            )

    # Holm-Bonferroni adjust L75 vs L0 p-values across the 4 models
    p_depth = [summary["broad_depth_sweep"][mk]["L75_vs_L0_paired"]["p_one_sided"] for mk in mkeys]
    p_depth_holm = holm_adjust(p_depth)
    p_live = [summary["broad_manifold_comparison_L75"][mk]["live_vs_static_paired"]["p_two_sided"] for mk in mkeys]
    p_live_holm = holm_adjust(p_live)
    summary["holm_adjusted"] = {
        "broad_L75_gt_L0_p_holm": dict(zip(mkeys, p_depth_holm)),
        "broad_live_vs_static_p_holm": dict(zip(mkeys, p_live_holm)),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "part1_rigid_overlap_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\n=== M2D-L22 Part 1 COMPLETE -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
