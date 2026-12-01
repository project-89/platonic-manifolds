#!/usr/bin/env python3
"""
Track A Step 1: Strictly Train+Val Hyperparameter Calibration for the Full 50,257-Token
WikiText-103 Fiber-Bundle Pure-Physics Hybrid Language Model (`zero_nn v0.5.0`).

STRICT HYGIENE:
  - Uses ONLY WikiText-103 `train` (119,085,169 tokens) and `val` (60 complete Wikipedia
    articles, 242,366 transitions); `test` is discarded immediately upon loading the archive
    and NEVER inspected.
  - Zero neural networks, zero backpropagation, zero autograd, zero SGD, zero LLM access.
  - All Chen & Goodman Modified Kneser-Ney discounts (MKN-2, MKN-3, MKN-4) are computed
    strictly in closed form from ALL train n-gram count-of-counts (zero val/test dependence).
  - Locks every standalone and hybrid hyperparameter (including per-comparator betas on wide
    interior grids at exact canonical Gibbs temperature tau_mkn = 1.0) into
    `val_calibration_fiber_bundle_50k.json`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
_PLATONIC_CANDIDATES = [
    ROOT.parents[4] / "coherence-lattice" / "platonic-manifolds",
    ROOT.parents[3] / "coherence-lattice" / "platonic-manifolds",
]
PLATONIC_ROOT = next(p for p in _PLATONIC_CANDIDATES if (p / "zero_nn").exists())
TOK_PATH = ROOT.parent.parent / "coherence-lattice-compression" / "results" / "gate20a_v2_dryrun_svd" / "wikitext103_gpt2_tokens.pt"
CACHE_DIR = ROOT / "cache"
PREV_CAL_JSON = ROOT / "val_calibration_organ4_procrustes_50k.json"
PREREG_MD = ROOT / "PREREGISTRATION_FIBER_BUNDLE_50K_LM.md"
OUT_JSON = ROOT / "val_calibration_fiber_bundle_50k.json"
HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
GPT2_SNAP = HF_HUB / "models--gpt2" / "snapshots" / "607a30d783dfa663caf39e06633721c8d4cfcd7e"

if str(PLATONIC_ROOT) not in sys.path:
    sys.path.insert(0, str(PLATONIC_ROOT))

from zero_nn import (
    build_centered_semantic_atlas,
    build_exact_mkn_prob_batch,
    compute_exact_train_4gram_discounts,
    fit_abelian_torus_u1,
    fit_mkn3_eval_tables,
    fit_mkn4_eval_tables,
    fit_procrustes_orthogonal,
    fit_ridge_linear_operator,
    real_schur_torus_basis,
    relax_spherical_nematic_batch_diagnostics,
    rollout_causal_semantic_base,
)

EOS_ID = 50256
V = 50257


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_wiki_article_title(txt: str) -> bool:
    if not re.match(r"^=\s+[^=].*[^=]\s+=$", txt):
        return False
    inner = txt[1:-1].strip()
    if re.match(r"^\d+(\.\d+)?\s+[a-z]", inner):
        return False
    return True


def group_articles_blocks(toks: np.ndarray, tokenizer: Any) -> List[List[np.ndarray]]:
    eos_pos = np.flatnonzero(toks == EOS_ID)
    blocks: List[np.ndarray] = []
    s = 0
    for ep in eos_pos.tolist():
        blocks.append(toks[s:ep])
        s = ep + 1
    if s < len(toks):
        blocks.append(toks[s:])

    articles: List[List[np.ndarray]] = []
    cur: List[np.ndarray] = []
    for blk in blocks:
        txt = tokenizer.decode(blk.tolist()).strip()
        if is_wiki_article_title(txt):
            if cur:
                articles.append(cur)
            cur = [blk]
        else:
            cur.append(blk)
    if cur:
        articles.append(cur)
    return articles


def solve_uw_banks(npz_path: Path, prev_hp: Dict[str, Any]) -> Dict[str, Any]:
    dat = np.load(npz_path)
    tok_to_slot = dat["tok_to_slot"]
    counts = dat["counts"]
    M_glob, G_glob = dat["M_glob"], dat["G_glob"]
    M_slots, G_slots = dat["M_slots"], dat["G_slots"]
    K, d, _ = M_slots.shape
    lam_p = float(prev_hp["reg_lam_proc"])
    cs_cfg = prev_hp["ridge_count_scaled_opt"]
    eye_p = lam_p * np.eye(d, dtype=np.float64)

    R_proc = np.empty((K + 1, d, d), dtype=np.float64)
    R_ab = np.empty((K + 1, d, d), dtype=np.float64)
    R_rcs = np.empty((K + 1, d, d), dtype=np.float64)

    R_fb = fit_procrustes_orthogonal(M_glob + eye_p)
    Q_ab = real_schur_torus_basis(R_fb)
    R_proc[:] = R_fb
    R_ab[:] = fit_abelian_torus_u1(M_glob + eye_p, Q_basis=Q_ab)
    R_rcs[:] = fit_ridge_linear_operator(
        G_glob, M_glob,
        reg_lam=float(cs_cfg["lam_rel"]) * (float(counts[K]) / float(d)),
        shrink_to_identity=bool(cs_cfg["shrink_to_identity"]),
    )

    fitted: List[int] = []
    for s in range(K):
        if int(counts[s]) < 50:
            continue
        R_proc[s] = fit_procrustes_orthogonal(M_slots[s] + eye_p)
        R_ab[s] = fit_abelian_torus_u1(M_slots[s] + eye_p, Q_basis=Q_ab)
        R_rcs[s] = fit_ridge_linear_operator(
            G_slots[s], M_slots[s],
            reg_lam=float(cs_cfg["lam_rel"]) * (float(counts[s]) / float(d)),
            shrink_to_identity=bool(cs_cfg["shrink_to_identity"]),
        )
        fitted.append(s)

    rng = np.random.default_rng(911)
    f_arr = np.asarray(fitted, dtype=np.int64)
    sh = rng.permutation(f_arr)
    if np.array_equal(sh, f_arr):
        sh = np.roll(f_arr, 1)
    R_perm = R_proc.copy()
    R_perm[f_arr] = R_proc[sh]

    return {
        "tok_to_slot": tok_to_slot,
        "R_proc": R_proc.astype(np.float32),
        "R_ab": R_ab.astype(np.float32),
        "R_rcs": R_rcs.astype(np.float32),
        "R_perm": R_perm.astype(np.float32),
    }


def make_fiber_vec(
    U_out: np.ndarray, p1: np.ndarray, cur: np.ndarray, t2s: np.ndarray, R: np.ndarray | None, alpha: float
) -> np.ndarray:
    N = len(cur)
    d = U_out.shape[1]
    out = np.empty((N, d), dtype=np.float32)
    a = np.float32(alpha)
    oma = np.float32(1.0 - alpha)
    bs = 8192
    for s0 in range(0, N, bs):
        s1 = min(N, s0 + bs)
        uc = U_out[cur[s0:s1]]
        up = U_out[p1[s0:s1]]
        rot = up if R is None else np.einsum("ni,nij->nj", up, R[t2s[cur[s0:s1]]])
        q = oma * uc + a * rot if alpha < 1.0 else rot
        qn = np.linalg.norm(q, axis=1, keepdims=True)
        out[s0:s1] = np.where(qn > 1e-12, q / np.maximum(qn, 1e-12), uc)
    return out


def main() -> None:
    t0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    print(f"[{started_utc}] === Track A Val-Only Calibration (Fiber-Bundle 50K LM, v1.0.0) ===", flush=True)

    prev_cal = json.loads(PREV_CAL_JSON.read_text())
    prev_hp = prev_cal["locked_hyperparameters"]

    toks_dict = torch.load(TOK_PATH, map_location="cpu", weights_only=False)
    train_all = toks_dict["train"].numpy().astype(np.int32)
    val_all = toks_dict["val"].numpy().astype(np.int32)
    del toks_dict  # Immediately discard unused `test` split!

    gpt2_tok = AutoTokenizer.from_pretrained(str(GPT2_SNAP), local_files_only=True)
    val_articles = group_articles_blocks(val_all, gpt2_tok)
    val_sub_articles = val_articles[::4]
    assert len(val_articles) == 60, f"Expected 60 val articles, got {len(val_articles)}"
    print(f"Val articles: {len(val_articles)} (ValSub: {len(val_sub_articles)})", flush=True)

    atlas = np.load(CACHE_DIR / "cc_dirjw_p05_80st_s911.npz")
    U_out = atlas["U_out"].astype(np.float32)
    W_in = atlas["W_in"].astype(np.float32)
    train_uni = np.bincount(train_all, minlength=V).astype(np.int64)
    uni_no_eos = train_uni.copy()
    uni_no_eos[EOS_ID] = 0
    log_uni = np.log((uni_no_eos.astype(np.float64) + 1.0) / float(uni_no_eos.sum() + V)).astype(np.float32)

    bank_uw = solve_uw_banks(CACHE_DIR / "wt103_trigram_stats_k2000_uw.npz", prev_hp)
    t2s = bank_uw["tok_to_slot"]

    # Step 1: Exact full-train MKN-4 discounts + ValSub & ValFull MKN-3/MKN-4 tables
    print("\n--- Computing Exact Train-Only MKN-4 Discounts & Val MKN-3/MKN-4 Tables ---", flush=True)
    D4_exact, n_uniq_4_train = compute_exact_train_4gram_discounts(train_all, eos_id=EOS_ID)
    print(f"Exact Train MKN-4 discounts ({n_uniq_4_train:,} unique train 4-grams): D1={D4_exact[0]:.4f}, D2={D4_exact[1]:.4f}, D3+={D4_exact[2]:.4f}", flush=True)

    U_tmp, sif_tmp, _ = build_centered_semantic_atlas(U_out, train_uni, eos_id=EOS_ID, sif_a=1e-3, center=True)
    p2_sub, p1_sub, cur_sub, tgt_sub, _ = rollout_causal_semantic_base(val_sub_articles, U_tmp, sif_tmp, decay_lambda=0.98)
    p2_val, p1_val, cur_val, tgt_val, _ = rollout_causal_semantic_base(val_articles, U_tmp, sif_tmp, decay_lambda=0.98)
    N_sub, N_val = len(tgt_sub), len(tgt_val)
    print(f"ValSub transitions: {N_sub:,} | ValFull transitions: {N_val:,}", flush=True)

    mkn3_sub = fit_mkn3_eval_tables(train_all, p1_sub, cur_sub, vocab_size=V, eos_id=EOS_ID)
    mkn3_val = fit_mkn3_eval_tables(train_all, p1_val, cur_val, vocab_size=V, eos_id=EOS_ID)
    mkn4_val = fit_mkn4_eval_tables(
        train_all, p2_val, p1_val, cur_val, vocab_size=V, eos_id=EOS_ID, discounts_4=D4_exact
    )
    print(
        f"Exact Train MKN-3 D3={[round(x, 4) for x in mkn3_val.discounts_3]} "
        f"D2={[round(x, 4) for x in mkn3_val.discounts_2]} | Val matching 4-grams={mkn4_val.n_matching_unique_4grams:,}",
        flush=True,
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    W_t = torch.from_numpy(W_in.T.copy()).to(device)
    lu_t = torch.from_numpy(log_uni.copy()).to(device)

    # Step 2: Sweep (decay_lambda, sif_a) for Contractive Centered Semantic Base on ValSub
    print("\n--- Sweep 1: Contractive Centered Semantic Base (decay_lambda x sif_a) on ValSub ---", flush=True)
    lam_grid = [0.90, 0.94, 0.96, 0.98, 0.99, 0.995]
    sif_grid = [1e-4, 5e-4, 1e-3, 5e-3, float("inf")]
    beta_base_probe = [3.0, 5.0, 7.0, 9.0]

    # Precompute all semantic base candidate arrays on ValSub first so we do ONE single pass over MKN-3 batches!
    base_cands: Dict[str, np.ndarray] = {}
    for sa in sif_grid:
        U_s, sw_s, _ = build_centered_semantic_atlas(U_out, train_uni, eos_id=EOS_ID, sif_a=sa, center=True)
        sa_key = "unif" if math.isinf(sa) else f"{sa:g}"
        for dl in lam_grid:
            _, _, _, _, B_c = rollout_causal_semantic_base(val_sub_articles, U_s, sw_s, decay_lambda=dl)
            base_cands[f"lam={dl:.3f}_sif={sa_key}"] = B_c

    sw1_nlls: Dict[str, Dict[float, float]] = {k: {b: 0.0 for b in beta_base_probe} for k in base_cands}
    mkn3_sub_nll = 0.0
    bs = 512
    for s0 in range(0, N_sub, bs):
        s1 = min(N_sub, s0 + bs)
        P_b, _ = build_exact_mkn_prob_batch(mkn3_sub, cur_sub[s0:s1], mkn3_sub.ctx2_idx[s0:s1], dtype=np.float32)
        logP = torch.log(torch.from_numpy(P_b).to(device).clamp_min(1e-38))
        tb = torch.from_numpy(tgt_sub[s0:s1].astype(np.int64)).to(device)
        ar = torch.arange(s1 - s0, device=device)
        mkn3_sub_nll += float((torch.logsumexp(logP, dim=1) - logP[ar, tb]).sum().item())
        for ck, B_arr in base_cands.items():
            dots = torch.from_numpy(B_arr[s0:s1]).to(device) @ W_t
            for bv in beta_base_probe:
                lg = logP + float(bv) * dots
                sw1_nlls[ck][bv] += float((torch.logsumexp(lg, dim=1) - lg[ar, tb]).sum().item())

    del base_cands
    sw1_summary: Dict[str, Any] = {}
    best_sw1_key = ""
    best_sw1_nll = 1e9
    for ck, bd in sw1_nlls.items():
        b_best = min(bd, key=lambda x: bd[x])
        v_best = bd[b_best] / float(N_sub)
        sw1_summary[ck] = {"best_beta": b_best, "nll": round(v_best, 6), "ppl": round(math.exp(v_best), 2)}
        if v_best < best_sw1_nll:
            best_sw1_nll = v_best
            best_sw1_key = ck

    # Parse winning decay_lambda and sif_a
    best_lam = float(best_sw1_key.split("_")[0].split("=")[1])
    sif_str = best_sw1_key.split("=")[2]
    best_sif_a = float("inf") if sif_str == "unif" else float(sif_str)
    print(
        f"ValSub MKN-3 baseline PPL={math.exp(mkn3_sub_nll / N_sub):.2f} | "
        f"Best Semantic Base: {best_sw1_key} -> PPL={math.exp(best_sw1_nll):.2f}",
        flush=True,
    )

    # Step 3: Sweep Fiber Query Mode (blended alpha=0.45 vs pure rotated alpha=1.0) on ValSub inside MKN-3!
    print("\n--- Sweep 2: Backoff-Gated Syntax Fiber Mode (blended vs pure rotated) on ValSub ---", flush=True)
    f_proc_blend_sub = make_fiber_vec(U_out, p1_sub, cur_sub, t2s, bank_uw["R_proc"], alpha=float(prev_hp["alpha_lm_proc"]))
    f_proc_pure_sub = make_fiber_vec(U_out, p1_sub, cur_sub, t2s, bank_uw["R_proc"], alpha=1.0)
    fib_mode_grid = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    sw2_nlls = {"blend_a045": {b: 0.0 for b in fib_mode_grid}, "pure_rot_a100": {b: 0.0 for b in fib_mode_grid}}
    for s0 in range(0, N_sub, bs):
        s1 = min(N_sub, s0 + bs)
        P_b, g3_b = build_exact_mkn_prob_batch(mkn3_sub, cur_sub[s0:s1], mkn3_sub.ctx2_idx[s0:s1], dtype=np.float32)
        logP = torch.log(torch.from_numpy(P_b).to(device).clamp_min(1e-38))
        g3_t = torch.from_numpy(g3_b).to(device).unsqueeze(1)
        tb = torch.from_numpy(tgt_sub[s0:s1].astype(np.int64)).to(device)
        ar = torch.arange(s1 - s0, device=device)
        for mname, Farr in [("blend_a045", f_proc_blend_sub), ("pure_rot_a100", f_proc_pure_sub)]:
            dots = torch.from_numpy(Farr[s0:s1]).to(device) @ W_t
            for bv in fib_mode_grid:
                lg = logP + (float(bv) * g3_t) * dots
                sw2_nlls[mname][bv] += float((torch.logsumexp(lg, dim=1) - lg[ar, tb]).sum().item())

    sw2_summary = {}
    for mname, bd in sw2_nlls.items():
        b_b = min(bd, key=lambda x: bd[x])
        v_b = bd[b_b] / float(N_sub)
        sw2_summary[mname] = {"best_beta": b_b, "nll": round(v_b, 6), "ppl": round(math.exp(v_b), 2)}
    best_fib_mode = min(sw2_summary, key=lambda k: sw2_summary[k]["nll"])
    print(f"Fiber mode sweep on ValSub: {sw2_summary} -> locked={best_fib_mode}", flush=True)

    # Build ALL Full-Val (60 articles, 242,366 transitions) Base and Fiber representations!
    print("\n--- Full-Val (60 Articles, 242,366 Transitions) Parameter Locks ---", flush=True)
    U_sem_c, sif_w_opt, _ = build_centered_semantic_atlas(U_out, train_uni, eos_id=EOS_ID, sif_a=best_sif_a, center=True)
    U_sem_u, _, _ = build_centered_semantic_atlas(U_out, train_uni, eos_id=EOS_ID, sif_a=best_sif_a, center=False)
    rng_null = np.random.default_rng(2026)
    U_rand = rng_null.standard_normal(U_out.shape).astype(np.float32)
    U_rand /= np.maximum(np.linalg.norm(U_rand, axis=1, keepdims=True), 1e-12)
    U_rand[EOS_ID] = 0.0

    _, _, _, _, B_sem_val = rollout_causal_semantic_base(val_articles, U_sem_c, sif_w_opt, decay_lambda=best_lam)
    _, _, _, _, B_unc_val = rollout_causal_semantic_base(val_articles, U_sem_u, sif_w_opt, decay_lambda=best_lam)
    _, _, _, _, B_rand_val = rollout_causal_semantic_base(val_articles, U_rand, sif_w_opt, decay_lambda=best_lam)

    use_pure_rot = best_fib_mode == "pure_rot_a100"
    a_proc = 1.0 if use_pure_rot else float(prev_hp["per_arm_alpha"]["procrustes_O128_gauge"])
    a_ab = 1.0 if use_pure_rot else float(prev_hp["per_arm_alpha"]["abelian_torus_op"])
    a_rcs = 1.0 if use_pure_rot else float(prev_hp["per_arm_alpha"]["ridge_count_scaled_opt"])
    a_id = 1.0 if use_pure_rot else float(prev_hp["per_arm_alpha"]["identity_op_val_alpha"])
    a_perm = 1.0 if use_pure_rot else float(prev_hp["per_arm_alpha"]["permuted_op_null"])

    # Standalone Fiber-Bundle always uses the val-locked lag-2 blended fiber alpha=0.45 (as in CONV-013)
    F_proc_sa_val = make_fiber_vec(U_out, p1_val, cur_val, t2s, bank_uw["R_proc"], alpha=float(prev_hp["alpha_lm_proc"]))
    F_proc_hyb_val = make_fiber_vec(U_out, p1_val, cur_val, t2s, bank_uw["R_proc"], alpha=a_proc)
    F_ab_hyb_val = make_fiber_vec(U_out, p1_val, cur_val, t2s, bank_uw["R_ab"], alpha=a_ab)
    F_rcs_hyb_val = make_fiber_vec(U_out, p1_val, cur_val, t2s, bank_uw["R_rcs"], alpha=a_rcs)
    F_id_hyb_val = make_fiber_vec(U_out, p1_val, cur_val, t2s, None, alpha=a_id)
    F_perm_hyb_val = make_fiber_vec(U_out, p1_val, cur_val, t2s, bank_uw["R_perm"], alpha=a_perm)
    F_stat_val = U_out[cur_val]

    # Step 4: Lock Tier-1 Standalone Pure-Continuous parameters on Full Val
    sa_base_grid = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    sa_fb_f_grid = [6.0, 7.0, 8.0, 9.0, 10.0]
    sa_fb_b_grid = [1.5, 2.5, 3.5, 4.5, 5.5, 6.5]
    sa_unc_b_grid = [0.5, 1.5, 2.5, 3.5, 4.5]

    sa_only_nll = {b: 0.0 for b in sa_base_grid}
    sa_fb_nll = {(bf, bb): 0.0 for bf in sa_fb_f_grid for bb in sa_fb_b_grid}
    sa_unc_nll = {(bf, bb): 0.0 for bf in sa_fb_f_grid for bb in sa_unc_b_grid}

    for s0 in range(0, N_val, 1024):
        s1 = min(N_val, s0 + 1024)
        tb = torch.from_numpy(tgt_val[s0:s1].astype(np.int64)).to(device)
        ar = torch.arange(s1 - s0, device=device)
        df = torch.from_numpy(F_proc_sa_val[s0:s1]).to(device) @ W_t
        db = torch.from_numpy(B_sem_val[s0:s1]).to(device) @ W_t
        du = torch.from_numpy(B_unc_val[s0:s1]).to(device) @ W_t
        lu_row = lu_t.unsqueeze(0)
        for bb in sa_base_grid:
            lg = lu_row + float(bb) * db
            sa_only_nll[bb] += float((torch.logsumexp(lg, dim=1) - lg[ar, tb]).sum().item())
        for bf in sa_fb_f_grid:
            base_lg = lu_row + float(bf) * df
            for bb in sa_fb_b_grid:
                lg = base_lg + float(bb) * db
                sa_fb_nll[(bf, bb)] += float((torch.logsumexp(lg, dim=1) - lg[ar, tb]).sum().item())
            for bb in sa_unc_b_grid:
                lg = base_lg + float(bb) * du
                sa_unc_nll[(bf, bb)] += float((torch.logsumexp(lg, dim=1) - lg[ar, tb]).sum().item())

    sa_base_b = min(sa_only_nll, key=lambda x: sa_only_nll[x])
    sa_fb_bf, sa_fb_bb = min(sa_fb_nll, key=lambda x: sa_fb_nll[x])
    sa_unc_bf, sa_unc_bb = min(sa_unc_nll, key=lambda x: sa_unc_nll[x])
    print(
        f"Standalone Full-Val locks: sa_sem_base_only(b={sa_base_b}) PPL={math.exp(sa_only_nll[sa_base_b]/N_val):.2f} | "
        f"sa_fiber_bundle(bf={sa_fb_bf}, bb={sa_fb_bb}) PPL={math.exp(sa_fb_nll[(sa_fb_bf, sa_fb_bb)]/N_val):.2f} | "
        f"sa_fb_uncentered(bf={sa_unc_bf}, bb={sa_unc_bb}) PPL={math.exp(sa_unc_nll[(sa_unc_bf, sa_unc_bb)]/N_val):.2f}",
        flush=True,
    )

    # Step 4b: Sweep Spherical Relaxation gamma_nem on Standalone Fiber-Bundle (normalized combined query!) on ValSub, lock beta on ValFull
    Q_fb_val = float(sa_fb_bf) * F_proc_sa_val + float(sa_fb_bb) * B_sem_val
    Q_fb_norms = np.linalg.norm(Q_fb_val, axis=1, keepdims=True)
    Q_fb_unit_val = np.where(Q_fb_norms > 1e-12, Q_fb_val / np.maximum(Q_fb_norms, 1e-12), F_proc_sa_val).astype(np.float32)
    C_cov_w = (W_in.astype(np.float64).T @ W_in.astype(np.float64)) / float(V)

    gam_grid = [4.0, 8.0, 16.0, 32.0, 64.0]
    rel_beta_grid = [8.5, 9.5, 10.5, 11.5, 12.5]
    sw_gam: Dict[str, Any] = {}
    best_gam = 16.0
    best_gam_beta = 10.5
    best_gam_nll = 1e9
    # Use first 60,000 Val transitions for fast gamma_nem sweep, then verify best beta on full Val
    Q_fb_sub_60k = Q_fb_unit_val[:60000]
    tgt_sub_60k = tgt_val[:60000]
    for g in gam_grid:
        rd = relax_spherical_nematic_batch_diagnostics(Q_fb_sub_60k, C_cov_w, gamma_nem=float(g), steps=6, eta_init=0.25)
        Zr = rd["Z"].astype(np.float32)
        bn = {b: 0.0 for b in rel_beta_grid}
        for s0 in range(0, len(tgt_sub_60k), 1024):
            s1 = min(len(tgt_sub_60k), s0 + 1024)
            tb = torch.from_numpy(tgt_sub_60k[s0:s1].astype(np.int64)).to(device)
            ar = torch.arange(s1 - s0, device=device)
            dt = torch.from_numpy(Zr[s0:s1]).to(device) @ W_t
            for b in rel_beta_grid:
                lg = lu_t.unsqueeze(0) + float(b) * dt
                bn[b] += float((torch.logsumexp(lg, dim=1) - lg[ar, tb]).sum().item())
        bb = min(bn, key=lambda x: bn[x])
        vn = bn[bb] / float(len(tgt_sub_60k))
        sw_gam[str(g)] = {
            "best_beta": bb, "nll": round(vn, 6), "ppl": round(math.exp(vn), 2),
            "grad_init": round(rd["mean_grad_norm_init"], 4), "grad_final": round(rd["mean_grad_norm_final"], 4),
        }
        if vn < best_gam_nll:
            best_gam_nll = vn
            best_gam = float(g)
            best_gam_beta = float(bb)
    print(f"Standalone Fiber-Bundle relaxation gamma sweep: {sw_gam} -> locked g={best_gam}, b={best_gam_beta}", flush=True)

    # Step 5: SINGLE-PASS Full-Val (242,366 transitions) MKN-3 Hybrid Lock for ALL arms (tau_mkn = 1.0!) + Temperature Diagnostic
    print("\n--- Sweep 3: Full-Val (242,366 Transitions) Exact MKN-3 Hybrid Per-Arm Locks (tau=1.0) ---", flush=True)
    fib_b_grid = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    base_b_grid = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0]
    rand_b_grid = [0.25, 0.5, 1.0, 2.0, 4.0]
    joint_b_base = [4.0, 5.0, 6.0, 7.0, 8.0]
    joint_b_fib = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    tau_grid = [0.82, 0.86, 0.90, 0.92, 0.95, 0.98, 1.00]

    nll_mkn3_full = 0.0
    nll_mkn3_tau = {t: 0.0 for t in tau_grid}
    nll_rand = {b: 0.0 for b in rand_b_grid}
    nll_base_only = {b: 0.0 for b in base_b_grid}
    nll_fib_arms = {
        nm: {b: 0.0 for b in fib_b_grid}
        for nm in ("static_cc", "identity", "permuted", "abelian", "ridge_cs", "procrustes")
    }
    nll_joint_mkn3 = {(bb, bf): 0.0 for bb in joint_b_base for bf in joint_b_fib}

    for s0 in range(0, N_val, bs):
        s1 = min(N_val, s0 + bs)
        P_b, g3_b = build_exact_mkn_prob_batch(mkn3_val, cur_val[s0:s1], mkn3_val.ctx2_idx[s0:s1], dtype=np.float32)
        logP = torch.log(torch.from_numpy(P_b).to(device).clamp_min(1e-38))
        g3_t = torch.from_numpy(g3_b).to(device).unsqueeze(1)
        tb = torch.from_numpy(tgt_val[s0:s1].astype(np.int64)).to(device)
        ar = torch.arange(s1 - s0, device=device)

        nll_mkn3_full += float((torch.logsumexp(logP, dim=1) - logP[ar, tb]).sum().item())
        for tv in tau_grid:
            lg = float(tv) * logP
            nll_mkn3_tau[tv] += float((torch.logsumexp(lg, dim=1) - lg[ar, tb]).sum().item())

        d_base = torch.from_numpy(B_sem_val[s0:s1]).to(device) @ W_t
        d_rand = torch.from_numpy(B_rand_val[s0:s1]).to(device) @ W_t
        d_fibs = {
            "static_cc": torch.from_numpy(F_stat_val[s0:s1]).to(device) @ W_t,
            "identity": torch.from_numpy(F_id_hyb_val[s0:s1]).to(device) @ W_t,
            "permuted": torch.from_numpy(F_perm_hyb_val[s0:s1]).to(device) @ W_t,
            "abelian": torch.from_numpy(F_ab_hyb_val[s0:s1]).to(device) @ W_t,
            "ridge_cs": torch.from_numpy(F_rcs_hyb_val[s0:s1]).to(device) @ W_t,
            "procrustes": torch.from_numpy(F_proc_hyb_val[s0:s1]).to(device) @ W_t,
        }

        for b in rand_b_grid:
            lg = logP + float(b) * d_rand
            nll_rand[b] += float((torch.logsumexp(lg, dim=1) - lg[ar, tb]).sum().item())
        for b in base_b_grid:
            lg = logP + float(b) * d_base
            nll_base_only[b] += float((torch.logsumexp(lg, dim=1) - lg[ar, tb]).sum().item())
        for nm, df in d_fibs.items():
            gf = g3_t * df
            for b in fib_b_grid:
                lg = logP + float(b) * gf
                nll_fib_arms[nm][b] += float((torch.logsumexp(lg, dim=1) - lg[ar, tb]).sum().item())

        gp = g3_t * d_fibs["procrustes"]
        for bb in joint_b_base:
            lg_b = logP + float(bb) * d_base
            for bf in joint_b_fib:
                lg = lg_b + float(bf) * gp
                nll_joint_mkn3[(bb, bf)] += float((torch.logsumexp(lg, dim=1) - lg[ar, tb]).sum().item())

    best_tau_mkn3 = min(nll_mkn3_tau, key=lambda x: nll_mkn3_tau[x])
    best_rand_b = min(nll_rand, key=lambda x: nll_rand[x])
    best_base_only_b = min(nll_base_only, key=lambda x: nll_base_only[x])
    best_fib_betas = {nm: min(bd, key=lambda x: bd[x]) for nm, bd in nll_fib_arms.items()}
    j3_bb, j3_bf = min(nll_joint_mkn3, key=lambda x: nll_joint_mkn3[x])

    print(f"  ValFull MKN-3 exact PPL         = {math.exp(nll_mkn3_full/N_val):.2f}", flush=True)
    print(f"  ValFull MKN-3 tempered (tau={best_tau_mkn3}) = {math.exp(nll_mkn3_tau[best_tau_mkn3]/N_val):.2f}", flush=True)
    print(f"  ValFull MKN-3 + rand_null (b={best_rand_b}) = {math.exp(nll_rand[best_rand_b]/N_val):.2f}", flush=True)
    print(f"  ValFull MKN-3 + sem_base  (b={best_base_only_b}) = {math.exp(nll_base_only[best_base_only_b]/N_val):.2f}", flush=True)
    for nm, b_opt in best_fib_betas.items():
        print(f"  ValFull MKN-3 + g3*{nm:<10} (b={b_opt}) = {math.exp(nll_fib_arms[nm][b_opt]/N_val):.2f}", flush=True)
    print(f"  ValFull MKN-3 + FULL FIBER-BUNDLE (bb={j3_bb}, bf={j3_bf}) = {math.exp(nll_joint_mkn3[(j3_bb, j3_bf)]/N_val):.2f}", flush=True)

    # Step 6: SINGLE-PASS Full-Val (242,366 transitions) Exact MKN-4 Hybrid Lock (tau=1.0) + Exploratory Tempered MKN-3 FB
    print("\n--- Sweep 4: Full-Val Exact MKN-4 Hybrid Lock (tau=1.0) + Tempered Diagnostic ---", flush=True)
    nll_mkn4_full = 0.0
    nll_joint_mkn4 = {(bb, bf): 0.0 for bb in joint_b_base for bf in joint_b_fib}
    nll_mkn3_fb_temp = {t: 0.0 for t in [0.85, 0.88, 0.90, 0.92, 0.95, 1.00]}

    for s0 in range(0, N_val, bs):
        s1 = min(N_val, s0 + bs)
        P3_b, g3_b = build_exact_mkn_prob_batch(mkn3_val, cur_val[s0:s1], mkn3_val.ctx2_idx[s0:s1], dtype=np.float32)
        P4_b, g4_b = build_exact_mkn_prob_batch(
            mkn3_val, cur_val[s0:s1], mkn3_val.ctx2_idx[s0:s1],
            mkn4=mkn4_val, ctx3_batch=mkn4_val.ctx3_idx[s0:s1], dtype=np.float32,
        )
        logP3 = torch.log(torch.from_numpy(P3_b).to(device).clamp_min(1e-38))
        logP4 = torch.log(torch.from_numpy(P4_b).to(device).clamp_min(1e-38))
        g3_t = torch.from_numpy(g3_b).to(device).unsqueeze(1)
        g4_t = torch.from_numpy(g4_b).to(device).unsqueeze(1)
        tb = torch.from_numpy(tgt_val[s0:s1].astype(np.int64)).to(device)
        ar = torch.arange(s1 - s0, device=device)

        nll_mkn4_full += float((torch.logsumexp(logP4, dim=1) - logP4[ar, tb]).sum().item())
        d_base = torch.from_numpy(B_sem_val[s0:s1]).to(device) @ W_t
        d_proc = torch.from_numpy(F_proc_hyb_val[s0:s1]).to(device) @ W_t

        g4p = g4_t * d_proc
        for bb in joint_b_base:
            lg_b = logP4 + float(bb) * d_base
            for bf in joint_b_fib:
                lg = lg_b + float(bf) * g4p
                nll_joint_mkn4[(bb, bf)] += float((torch.logsumexp(lg, dim=1) - lg[ar, tb]).sum().item())

        fb3_delta = float(j3_bb) * d_base + (float(j3_bf) * g3_t) * d_proc
        for tv in nll_mkn3_fb_temp:
            lg = float(tv) * logP3 + fb3_delta
            nll_mkn3_fb_temp[tv] += float((torch.logsumexp(lg, dim=1) - lg[ar, tb]).sum().item())

    j4_bb, j4_bf = min(nll_joint_mkn4, key=lambda x: nll_joint_mkn4[x])
    best_tau_fb3 = min(nll_mkn3_fb_temp, key=lambda x: nll_mkn3_fb_temp[x])
    print(f"  ValFull MKN-4 exact PPL         = {math.exp(nll_mkn4_full/N_val):.2f}", flush=True)
    print(f"  ValFull MKN-4 + FULL FIBER-BUNDLE (bb={j4_bb}, bf={j4_bf}) = {math.exp(nll_joint_mkn4[(j4_bb, j4_bf)]/N_val):.2f}", flush=True)
    print(f"  ValFull MKN-3 FB tempered (tau={best_tau_fb3}) = {math.exp(nll_mkn3_fb_temp[best_tau_fb3]/N_val):.2f}", flush=True)

    finished_utc = datetime.now(timezone.utc).isoformat()
    receipt = {
        "version": "val_calibration_fiber_bundle_50k_1.0.0",
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "splits_used": ["train", "val"],
        "provenance": {
            "preregistration_sha256": sha256_file(PREREG_MD),
            "fiber_bundle_lm_sha256": sha256_file(PLATONIC_ROOT / "zero_nn" / "fiber_bundle_lm.py"),
            "procrustes_gauge_sha256": sha256_file(PLATONIC_ROOT / "zero_nn" / "procrustes_gauge.py"),
            "prev_val_calibration_sha256": sha256_file(PREV_CAL_JSON),
            "calibrate_script_sha256": sha256_file(Path(__file__).resolve()),
            "atlas_cache_sha256": sha256_file(CACHE_DIR / "cc_dirjw_p05_80st_s911.npz"),
            "trigram_uw_cache_sha256": sha256_file(CACHE_DIR / "wt103_trigram_stats_k2000_uw.npz"),
        },
        "train_exact_mkn_discounts": {
            "n_unique_train_trigrams": mkn3_val.n_unique_train_trigrams,
            "n_unique_lower_bigrams": mkn3_val.n_unique_lower_bigrams,
            "n_unique_train_4grams": n_uniq_4_train,
            "D2": [round(x, 6) for x in mkn3_val.discounts_2],
            "D3": [round(x, 6) for x in mkn3_val.discounts_3],
            "D4": [round(x, 6) for x in D4_exact],
        },
        "locked_hyperparameters": {
            "decay_lambda": best_lam,
            "sif_a": None if math.isinf(best_sif_a) else best_sif_a,
            "hybrid_fiber_mode": best_fib_mode,
            "sa_sem_base_only_beta": float(sa_base_b),
            "sa_fiber_bundle_beta_fib": float(sa_fb_bf),
            "sa_fiber_bundle_beta_base": float(sa_fb_bb),
            "sa_fb_uncentered_beta_fib": float(sa_unc_bf),
            "sa_fb_uncentered_beta_base": float(sa_unc_bb),
            "sa_fb_relax_gamma_nem": float(best_gam),
            "sa_fb_relax_beta": float(best_gam_beta),
            "sa_fb_relax_steps": 6,
            "hybrid_mkn3_random_sphere_beta": float(best_rand_b),
            "hybrid_mkn3_sem_base_only_beta": float(best_base_only_b),
            "hybrid_mkn3_gated_fiber_betas": {k: float(v) for k, v in best_fib_betas.items()},
            "hybrid_mkn3_full_fb_beta_base": float(j3_bb),
            "hybrid_mkn3_full_fb_beta_fib": float(j3_bf),
            "hybrid_mkn4_full_fb_beta_base": float(j4_bb),
            "hybrid_mkn4_full_fb_beta_fib": float(j4_bf),
            "diag_mkn3_tempered_tau": float(best_tau_mkn3),
            "diag_mkn3_fb_tempered_tau": float(best_tau_fb3),
        },
        "val_full_summary": {
            "n_articles": len(val_articles),
            "n_transitions": N_val,
            "symbolic_mkn3_ppl": round(math.exp(nll_mkn3_full / N_val), 2),
            "symbolic_mkn4_ppl": round(math.exp(nll_mkn4_full / N_val), 2),
            "symbolic_mkn3_tempered_ppl": round(math.exp(nll_mkn3_tau[best_tau_mkn3] / N_val), 2),
            "hybrid_mkn3_random_null_ppl": round(math.exp(nll_rand[best_rand_b] / N_val), 2),
            "hybrid_mkn3_sem_base_only_ppl": round(math.exp(nll_base_only[best_base_only_b] / N_val), 2),
            "hybrid_mkn3_gated_fiber_ppls": {
                k: round(math.exp(nll_fib_arms[k][b] / N_val), 2) for k, b in best_fib_betas.items()
            },
            "hybrid_mkn3_full_fb_ppl": round(math.exp(nll_joint_mkn3[(j3_bb, j3_bf)] / N_val), 2),
            "hybrid_mkn4_full_fb_ppl": round(math.exp(nll_joint_mkn4[(j4_bb, j4_bf)] / N_val), 2),
            "hybrid_mkn3_full_fb_tempered_ppl": round(math.exp(nll_mkn3_fb_temp[best_tau_fb3] / N_val), 2),
        },
        "sweeps": {
            "valsub_base_lam_sif": sw1_summary,
            "valsub_fiber_mode": sw2_summary,
            "sa_fb_relax_gamma": sw_gam,
            "valfull_mkn3_tau": {str(k): round(math.exp(v / N_val), 2) for k, v in nll_mkn3_tau.items()},
            "valfull_mkn3_sem_base": {str(k): round(math.exp(v / N_val), 2) for k, v in nll_base_only.items()},
            "valfull_mkn3_rand": {str(k): round(math.exp(v / N_val), 2) for k, v in nll_rand.items()},
            "valfull_mkn3_fib_arms": {
                nm: {str(b): round(math.exp(v / N_val), 2) for b, v in bd.items()}
                for nm, bd in nll_fib_arms.items()
            },
            "valfull_mkn3_joint": {
                f"bb={bb}_bf={bf}": round(math.exp(v / N_val), 2) for (bb, bf), v in nll_joint_mkn3.items()
            },
            "valfull_mkn4_joint": {
                f"bb={bb}_bf={bf}": round(math.exp(v / N_val), 2) for (bb, bf), v in nll_joint_mkn4.items()
            },
        },
    }
    OUT_JSON.write_text(json.dumps(receipt, indent=2))
    print(f"[{finished_utc}] === Val-Only Calibration COMPLETE in {receipt['elapsed_s']}s -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
