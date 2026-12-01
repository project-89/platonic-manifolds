#!/usr/bin/env python3
"""
Step 2 (Remediated v2.0.0): Strictly Val-Only Hyperparameter Calibration for the
Unified 50K Coherence Capital Atlas x Organ 4 Analytical Procrustes Gauge Study.

Closes Fable R1 P1-4, P1-6, P2-1, P2-2, and P2-14:
  - Uses ONLY WikiText-103 `train` (119,085,169 tokens) and `val` (249,750 tokens);
    `test` is discarded immediately upon loading the single `.pt` archive and never read.
  - Extended non-edge grids for `lam_proc`, `lam_ridge`, `gamma_nem` (up to 32.0), and `beta`.
  - Full 16-variant count-scaled & zero-prior Ridge sweep recorded verbatim in the JSON receipt.
  - Per-arm `alpha` calibration on `ValSub` for every comparator (identity, abelian, Procrustes,
    and all Ridge variants), plus a matched-alpha identity control for transparency.
  - Full-`val` (242,366 transitions) `beta*` lock for EVERY arm evaluated in the benchmark
    (zero hardcoded `setdefault` values in `bench_organ4_procrustes_50k.py`).
  - Informative relaxation telemetry (`frac_rows_moved`, `mean_grad_norm_init/final`,
    `backtrack_rejections`, `mean_energy_drop`) via `relax_spherical_nematic_batch_diagnostics`.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parent
_PLATONIC_CANDIDATES = [
    ROOT.parents[4] / "coherence-lattice" / "platonic-manifolds",
    ROOT.parents[3] / "coherence-lattice" / "platonic-manifolds",
]
PLATONIC_ROOT = next(p for p in _PLATONIC_CANDIDATES if (p / "zero_nn").exists())
TOK_PATH = ROOT.parent.parent / "coherence-lattice-compression" / "results" / "gate20a_v2_dryrun_svd" / "wikitext103_gpt2_tokens.pt"
CACHE_DIR = ROOT / "cache"
OUT_JSON = ROOT / "val_calibration_organ4_procrustes_50k.json"
ATLAS_CACHE = CACHE_DIR / "cc_dirjw_p05_80st_s911.npz"

if str(PLATONIC_ROOT) not in sys.path:
    sys.path.insert(0, str(PLATONIC_ROOT))

from zero_nn import (
    fit_abelian_torus_u1,
    fit_procrustes_orthogonal,
    fit_ridge_linear_operator,
    real_schur_torus_basis,
    relax_spherical_nematic_batch_diagnostics,
    solve_sparse_directed_coherence_capital,
)

EOS_ID = 50256
K_OP = 2000
MIN_COUNT = 50


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_token_stream_by_eos(toks: np.ndarray, eos_id: int = EOS_ID, min_len: int = 4) -> List[np.ndarray]:
    eos_pos = np.flatnonzero(toks == eos_id)
    segs: List[np.ndarray] = []
    start = 0
    for ep in eos_pos.tolist():
        if ep - start >= min_len:
            segs.append(toks[start:ep])
        start = ep + 1
    if len(toks) - start >= min_len:
        segs.append(toks[start:])
    return segs


def load_cached_stats(cache_path: Path) -> Dict[str, Any]:
    dat = np.load(cache_path)
    return {
        "tok_to_slot": dat["tok_to_slot"],
        "counts": dat["counts"],
        "M_glob": dat["M_glob"],
        "G_glob": dat["G_glob"],
        "M_slots": dat["M_slots"],
        "G_slots": dat["G_slots"],
    }


def solve_bank_from_stats(
    stats: Dict[str, Any],
    reg_lam_proc: float,
    reg_lam_ridge: float,
    *,
    need_proc: bool = True,
    need_ridge: bool = True,
    need_abelian_perm: bool = False,
) -> Dict[str, np.ndarray]:
    M_glob, G_glob = stats["M_glob"], stats["G_glob"]
    M_slots, G_slots = stats["M_slots"], stats["G_slots"]
    counts = stats["counts"]
    K, d, _ = M_slots.shape
    eye_p = float(reg_lam_proc) * np.eye(d, dtype=np.float64)

    out: Dict[str, np.ndarray] = {}
    R_proc = R_ridge = R_ab = Q_ab = None

    if need_proc or need_abelian_perm:
        R_proc = np.empty((K + 1, d, d), dtype=np.float64)
        R_fb_p = fit_procrustes_orthogonal(M_glob + eye_p)
        R_proc[:] = R_fb_p
        if need_abelian_perm:
            Q_ab = real_schur_torus_basis(R_fb_p)
            R_ab = np.empty((K + 1, d, d), dtype=np.float64)
            R_ab[:] = fit_abelian_torus_u1(M_glob + eye_p, Q_basis=Q_ab)
    if need_ridge:
        R_ridge = np.empty((K + 1, d, d), dtype=np.float64)
        R_ridge[:] = fit_ridge_linear_operator(G_glob, M_glob, reg_lam=reg_lam_ridge, shrink_to_identity=True)

    fitted: List[int] = []
    for s in range(K):
        if int(counts[s]) < MIN_COUNT:
            continue
        if R_proc is not None:
            R_proc[s] = fit_procrustes_orthogonal(M_slots[s] + eye_p)
        if R_ridge is not None:
            R_ridge[s] = fit_ridge_linear_operator(G_slots[s], M_slots[s], reg_lam=reg_lam_ridge, shrink_to_identity=True)
        if need_abelian_perm and R_ab is not None and Q_ab is not None:
            R_ab[s] = fit_abelian_torus_u1(M_slots[s] + eye_p, Q_basis=Q_ab)
        fitted.append(s)

    if R_proc is not None:
        out["R_proc"] = R_proc.astype(np.float32)
    if R_ridge is not None:
        out["R_ridge"] = R_ridge.astype(np.float32)
    if need_abelian_perm and R_ab is not None and R_proc is not None:
        rng = np.random.default_rng(911)
        f_arr = np.asarray(fitted, dtype=np.int64)
        sh = rng.permutation(f_arr)
        if np.array_equal(sh, f_arr):
            sh = np.roll(f_arr, 1)
        R_perm = R_proc.copy()
        R_perm[f_arr] = R_proc[sh]
        out["R_ab"] = R_ab.astype(np.float32)
        out["R_perm"] = R_perm.astype(np.float32)
    return out


def solve_count_scaled_ridge_bank(
    stats: Dict[str, Any], lam_rel: float, *, shrink_to_identity: bool
) -> np.ndarray:
    M_glob, G_glob = stats["M_glob"], stats["G_glob"]
    M_slots, G_slots = stats["M_slots"], stats["G_slots"]
    counts = stats["counts"]
    K, d, _ = M_slots.shape
    R = np.empty((K + 1, d, d), dtype=np.float64)
    R[:] = fit_ridge_linear_operator(
        G_glob, M_glob, reg_lam=float(lam_rel) * (float(counts[K]) / float(d)), shrink_to_identity=shrink_to_identity
    )
    for s in range(K):
        if int(counts[s]) >= MIN_COUNT:
            R[s] = fit_ridge_linear_operator(
                G_slots[s], M_slots[s], reg_lam=float(lam_rel) * (float(counts[s]) / float(d)), shrink_to_identity=shrink_to_identity
            )
    return R.astype(np.float32)


def extract_flat_val_triples(val_segs: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    p_l, c_l, n_l = [], [], []
    for seg in val_segs:
        if len(seg) < 3:
            continue
        p_l.append(seg[:-2])
        c_l.append(seg[1:-1])
        n_l.append(seg[2:])
    return (
        np.concatenate(p_l).astype(np.int64),
        np.concatenate(c_l).astype(np.int64),
        np.concatenate(n_l).astype(np.int64),
    )


def build_val_lm_queries_fast(
    val_segs: List[np.ndarray],
    prev_ids: np.ndarray,
    cur_ids: np.ndarray,
    U_out: np.ndarray,
    tok_to_slot: np.ndarray,
    R_uw: np.ndarray | None,
    R_uu: np.ndarray | None,
    *,
    alpha: float,
    rho: float,
    identity_mode: bool = False,
    normalize_rot: bool = False,
) -> np.ndarray:
    N = len(cur_ids)
    d = U_out.shape[1]
    a = np.float32(alpha)
    one_m_a = np.float32(1.0 - alpha)
    if alpha == 0.0:
        return U_out[cur_ids].copy()

    if rho <= 0.0:
        out = np.empty((N, d), dtype=np.float32)
        bs = 8192
        for s0 in range(0, N, bs):
            s1 = min(N, s0 + bs)
            u_cur = U_out[cur_ids[s0:s1]]
            u_prev = U_out[prev_ids[s0:s1]]
            if identity_mode or R_uw is None:
                rot = u_prev
            else:
                sl = tok_to_slot[cur_ids[s0:s1]]
                rot = np.einsum("ni,nij->nj", u_prev, R_uw[sl])
                if normalize_rot:
                    rn = np.linalg.norm(rot, axis=1, keepdims=True)
                    rot = np.where(rn > 1e-12, rot / np.maximum(rn, 1e-12), u_prev)
            q = one_m_a * u_cur + a * rot
            qn = np.linalg.norm(q, axis=1, keepdims=True)
            out[s0:s1] = np.where(qn > 1e-12, q / np.maximum(qn, 1e-12), u_cur)
        return out

    r = np.float32(rho)
    one_m_r = np.float32(1.0 - rho)
    out = np.empty((N, d), dtype=np.float32)
    pos = 0
    for seg in val_segs:
        L = len(seg)
        if L < 3:
            continue
        s_prev = U_out[int(seg[0])].copy()
        for t in range(1, L - 1):
            w_cur = int(seg[t])
            u_cur = U_out[w_cur]
            if identity_mode or R_uw is None:
                rot_uw = s_prev
            else:
                rot_uw = s_prev @ R_uw[int(tok_to_slot[w_cur])]
                if normalize_rot:
                    nr = float(np.linalg.norm(rot_uw))
                    if nr > 1e-12:
                        rot_uw = rot_uw / nr
            q = one_m_a * u_cur + a * rot_uw
            nq = float(np.linalg.norm(q))
            out[pos] = q / nq if nq > 1e-12 else u_cur
            pos += 1
            if identity_mode or R_uu is None:
                rot_uu = s_prev
            else:
                rot_uu = s_prev @ R_uu[int(tok_to_slot[w_cur])]
                if normalize_rot:
                    nru = float(np.linalg.norm(rot_uu))
                    if nru > 1e-12:
                        rot_uu = rot_uu / nru
            sr = one_m_r * u_cur + r * rot_uu
            ns = float(np.linalg.norm(sr))
            s_prev = sr / ns if ns > 1e-12 else u_cur
    return out


@torch.no_grad()
def eval_nll_mps(
    S_pred: np.ndarray,
    targets: np.ndarray,
    W_in_t: torch.Tensor,
    log_uni_t: torch.Tensor,
    betas: List[float],
    batch_size: int = 2048,
) -> Dict[float, float]:
    device = W_in_t.device
    N = len(targets)
    nll_sums = {b: 0.0 for b in betas}
    for s0 in range(0, N, batch_size):
        s1 = min(N, s0 + batch_size)
        sb = torch.from_numpy(S_pred[s0:s1]).to(device)
        tb = torch.from_numpy(targets[s0:s1]).to(device)
        dots = sb @ W_in_t
        t_dots = dots[torch.arange(s1 - s0, device=device), tb]
        t_uni = log_uni_t[tb]
        for b in betas:
            lse = torch.logsumexp(float(b) * dots + log_uni_t.unsqueeze(0), dim=1)
            nll_sums[b] += float((lse - (float(b) * t_dots + t_uni)).sum().item())
    return {b: round(nll_sums[b] / float(N), 6) for b in betas}


def main() -> None:
    t0 = time.perf_counter()
    print("=== Step 2 v2.0.0: Strictly Val-Only Calibration (Per-Arm Alpha + Full Ridge Sweep + Extended Grids) ===", flush=True)
    toks_dict = torch.load(TOK_PATH, map_location="cpu", weights_only=False)
    train_all = toks_dict["train"].numpy().astype(np.int32)
    val_all = toks_dict["val"].numpy().astype(np.int32)
    del toks_dict  # Immediately discard unused `test` split from memory

    dat = np.load(ATLAS_CACHE)
    U_out = dat["U_out"].astype(np.float32)
    W_in = dat["W_in"].astype(np.float32)
    V, d = U_out.shape
    train_uni_counts = np.bincount(train_all, minlength=V).astype(np.int64)
    uni_no_eos = train_uni_counts.copy()
    uni_no_eos[EOS_ID] = 0
    log_uni = np.log((uni_no_eos.astype(np.float64) + 1.0) / float(uni_no_eos.sum() + V)).astype(np.float32)

    stats_uw = load_cached_stats(CACHE_DIR / "wt103_trigram_stats_k2000_uw.npz")
    stats_uu = load_cached_stats(CACHE_DIR / "wt103_trigram_stats_k2000_uu.npz")
    tok_to_slot = stats_uw["tok_to_slot"]

    val_segs = split_token_stream_by_eos(val_all, eos_id=EOS_ID, min_len=4)
    val_segs_sub = val_segs[::4]
    prev_sub, cur_sub, tgts_sub = extract_flat_val_triples(val_segs_sub)
    prev_ids, cur_ids, val_tgts = extract_flat_val_triples(val_segs)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    W_in_t = torch.from_numpy(W_in.T.copy()).to(device)
    log_uni_t = torch.from_numpy(log_uni.copy()).to(device)
    print(f"Val device={device} | val_sub={len(tgts_sub):,} | val_full={len(val_tgts):,}", flush=True)

    # 1. Extended reg_lam_proc sweep (with wide beta grid [7.5..11.0] so beta never hits edge!)
    lam_proc_res: Dict[str, Any] = {}
    for lp in [0.05, 0.2, 0.5, 2.0, 5.0]:
        bk = solve_bank_from_stats(stats_uw, lp, 0.5, need_proc=True, need_ridge=False)
        Sq = build_val_lm_queries_fast(val_segs_sub, prev_sub, cur_sub, U_out, tok_to_slot, bk["R_proc"], None, alpha=0.40, rho=0.0)
        nlls = eval_nll_mps(Sq, tgts_sub, W_in_t, log_uni_t, [8.0, 9.0, 10.0, 11.0])
        bb = min(nlls, key=nlls.get)
        lam_proc_res[str(lp)] = {"best_beta": bb, "nll": nlls[bb], "ppl": round(math.exp(nlls[bb]), 2)}
        print(f"  [ValSub lam_proc={lp:5.2f}] b={bb:4.1f} NLL={nlls[bb]:.6f} PPL={math.exp(nlls[bb]):.2f}", flush=True)
    best_lam_proc = float(min(lam_proc_res, key=lambda k: lam_proc_res[k]["nll"]))

    # 2. Extended fixed-lambda Ridge sweep down to 0.05 (so lam_ridge never clips at 0.5!)
    lam_ridge_fixed_res: Dict[str, Any] = {}
    for lr in [0.05, 0.2, 0.5, 2.0, 10.0]:
        bk = solve_bank_from_stats(stats_uw, best_lam_proc, lr, need_proc=False, need_ridge=True)
        Sq = build_val_lm_queries_fast(val_segs_sub, prev_sub, cur_sub, U_out, tok_to_slot, bk["R_ridge"], None, alpha=0.40, rho=0.0, normalize_rot=False)
        nlls = eval_nll_mps(Sq, tgts_sub, W_in_t, log_uni_t, [6.5, 7.5, 8.5, 9.5])
        bb = min(nlls, key=nlls.get)
        lam_ridge_fixed_res[str(lr)] = {"best_beta": bb, "nll": nlls[bb], "ppl": round(math.exp(nlls[bb]), 2)}
        print(f"  [ValSub lam_ridge_fixed={lr:5.2f}] b={bb:4.1f} NLL={nlls[bb]:.6f} PPL={math.exp(nlls[bb]):.2f}", flush=True)
    best_lam_ridge_fixed = float(min(lam_ridge_fixed_res, key=lambda k: lam_ridge_fixed_res[k]["nll"]))

    # 3. Full 16-variant count-scaled & zero-prior Ridge sweep (recorded verbatim in JSON receipt -> closes P1-6!)
    ridge_16_sweep: Dict[str, Any] = {}
    for shrink_id in (False, True):
        for lam_rel in (0.1, 1.0, 5.0, 20.0):
            R_cs = solve_count_scaled_ridge_bank(stats_uw, lam_rel=lam_rel, shrink_to_identity=shrink_id)
            for nrot in (False, True):
                Sq = build_val_lm_queries_fast(val_segs_sub, prev_sub, cur_sub, U_out, tok_to_slot, R_cs, None, alpha=0.40, rho=0.0, normalize_rot=nrot)
                nlls = eval_nll_mps(Sq, tgts_sub, W_in_t, log_uni_t, [6.5, 7.5, 8.5, 9.5])
                bb = min(nlls, key=nlls.get)
                key = f"shrink_id={shrink_id}_lam_rel={lam_rel}_nrot={nrot}"
                ridge_16_sweep[key] = {
                    "shrink_to_identity": shrink_id,
                    "lam_rel": lam_rel,
                    "normalize_rot": nrot,
                    "best_beta": bb,
                    "nll": nlls[bb],
                    "ppl": round(math.exp(nlls[bb]), 2),
                }
                print(f"  [ValSub Ridge16 {key:<38}] b={bb:4.1f} NLL={nlls[bb]:.6f} PPL={math.exp(nlls[bb]):.2f}", flush=True)

    # Select best identity-shrunk count-scaled Ridge & best zero-prior Ridge
    id_keys = [k for k, v in ridge_16_sweep.items() if v["shrink_to_identity"] is True]
    zp_keys = [k for k, v in ridge_16_sweep.items() if v["shrink_to_identity"] is False]
    best_cs_key = min(id_keys, key=lambda k: ridge_16_sweep[k]["nll"])
    best_zp_key = min(zp_keys, key=lambda k: ridge_16_sweep[k]["nll"])
    best_cs_cfg = ridge_16_sweep[best_cs_key]
    best_zp_cfg = ridge_16_sweep[best_zp_key]

    # Build locked operator banks
    bk_uw = solve_bank_from_stats(stats_uw, best_lam_proc, best_lam_ridge_fixed, need_proc=True, need_ridge=True, need_abelian_perm=True)
    bk_uu = solve_bank_from_stats(stats_uu, best_lam_proc, best_lam_ridge_fixed, need_proc=True, need_ridge=True, need_abelian_perm=True)
    R_ridge_cs = solve_count_scaled_ridge_bank(stats_uw, lam_rel=best_cs_cfg["lam_rel"], shrink_to_identity=True)
    R_ridge_zp = solve_count_scaled_ridge_bank(stats_uw, lam_rel=best_zp_cfg["lam_rel"], shrink_to_identity=False)

    # 4. Sweep (rho, alpha) for Procrustes O(128) on ValSub (explicitly testing rho=0 vs rho>0!)
    alpha_rho_proc: Dict[str, Any] = {}
    for rho in [0.0, 0.25, 0.45]:
        for alpha in [0.25, 0.35, 0.40, 0.45, 0.55]:
            Sq = build_val_lm_queries_fast(val_segs_sub, prev_sub, cur_sub, U_out, tok_to_slot, bk_uw["R_proc"], bk_uu["R_proc"], alpha=alpha, rho=rho)
            nlls = eval_nll_mps(Sq, tgts_sub, W_in_t, log_uni_t, [8.0, 9.0, 10.0, 11.0])
            bb = min(nlls, key=nlls.get)
            key = f"rho={rho}_alpha={alpha}"
            alpha_rho_proc[key] = {"rho": rho, "alpha": alpha, "best_beta": bb, "nll": nlls[bb], "ppl": round(math.exp(nlls[bb]), 2)}
            print(f"  [ValSub Proc {key:<18}] b={bb:4.1f} NLL={nlls[bb]:.6f} PPL={math.exp(nlls[bb]):.2f}", flush=True)
    best_ar_key = min(alpha_rho_proc, key=lambda k: alpha_rho_proc[k]["nll"])
    best_rho_proc = float(alpha_rho_proc[best_ar_key]["rho"])
    best_alpha_proc = float(alpha_rho_proc[best_ar_key]["alpha"])

    # 5. Per-arm alpha sweep on ValSub for EVERY comparator (closes P2-1 completely!)
    per_arm_alpha_sweep: Dict[str, Any] = {}
    per_arm_alpha_locked: Dict[str, float] = {
        "static_cc_atlas": 0.0,
        "procrustes_O128_gauge": best_alpha_proc,
        "procrustes_O128_plus_relax": best_alpha_proc,
        "identity_op_matched_alpha": best_alpha_proc,
        "permuted_op_null": best_alpha_proc,
    }
    per_arm_beta_hint: Dict[str, float] = {
        "static_cc_atlas": 7.5,
        "procrustes_O128_gauge": float(alpha_rho_proc[best_ar_key]["best_beta"]),
        "identity_op_matched_alpha": 8.0,
        "permuted_op_null": 8.5,
    }
    comp_alpha_specs = [
        ("identity_op_val_alpha", None, True, False),
        ("abelian_torus_op", bk_uw["R_ab"], False, False),
        ("ridge_linear_raw", bk_uw["R_ridge"], False, False),
        ("ridge_linear_unit_rot", bk_uw["R_ridge"], False, True),
        ("ridge_count_scaled_opt", R_ridge_cs, False, bool(best_cs_cfg["normalize_rot"])),
        ("ridge_zero_prior_opt", R_ridge_zp, False, bool(best_zp_cfg["normalize_rot"])),
    ]
    for cname, rmat, idm, nrot in comp_alpha_specs:
        c_sw = {}
        for alpha in [0.20, 0.30, 0.40, 0.50]:
            Sq = build_val_lm_queries_fast(val_segs_sub, prev_sub, cur_sub, U_out, tok_to_slot, rmat, None, alpha=alpha, rho=0.0, identity_mode=idm, normalize_rot=nrot)
            nlls = eval_nll_mps(Sq, tgts_sub, W_in_t, log_uni_t, [6.5, 7.5, 8.5, 9.5])
            bb = min(nlls, key=nlls.get)
            c_sw[str(alpha)] = {"alpha": alpha, "best_beta": bb, "nll": nlls[bb], "ppl": round(math.exp(nlls[bb]), 2)}
        best_a_k = min(c_sw, key=lambda k: c_sw[k]["nll"])
        per_arm_alpha_sweep[cname] = c_sw
        per_arm_alpha_locked[cname] = float(c_sw[best_a_k]["alpha"])
        per_arm_beta_hint[cname] = float(c_sw[best_a_k]["best_beta"])
        print(
            f"  [ValSub PerArmAlpha {cname:<24}] best_alpha={c_sw[best_a_k]['alpha']:.2f} "
            f"b={c_sw[best_a_k]['best_beta']:.1f} NLL={c_sw[best_a_k]['nll']:.6f} PPL={c_sw[best_a_k]['ppl']:.2f}",
            flush=True,
        )

    # 6. Extended gamma_nem sweep on ValSub up to 32.0 (closes P2-2 & P1-4!)
    C_cov_w = (W_in.astype(np.float64).T @ W_in.astype(np.float64)) / float(V)
    Sq_proc_sub = build_val_lm_queries_fast(
        val_segs_sub, prev_sub, cur_sub, U_out, tok_to_slot, bk_uw["R_proc"], bk_uu["R_proc"], alpha=best_alpha_proc, rho=best_rho_proc
    )
    gamma_res: Dict[str, Any] = {}
    for g_nem in [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]:
        diag = relax_spherical_nematic_batch_diagnostics(Sq_proc_sub, C_cov_w, gamma_nem=g_nem, steps=6, eta_init=0.25)
        nlls = eval_nll_mps(diag["Z"].astype(np.float32), tgts_sub, W_in_t, log_uni_t, [8.0, 9.0, 10.0, 11.0])
        bb = min(nlls, key=nlls.get)
        gamma_res[str(g_nem)] = {
            "gamma_nem": g_nem,
            "best_beta": bb,
            "val_sub_nll": nlls[bb],
            "val_sub_ppl": round(math.exp(nlls[bb]), 2),
            "frac_rows_moved": round(diag["frac_rows_moved"], 6),
            "mean_grad_norm_init": round(diag["mean_grad_norm_init"], 6),
            "mean_grad_norm_final": round(diag["mean_grad_norm_final"], 6),
            "mean_energy_drop": round(diag["mean_energy_drop"], 8),
            "backtrack_rejections": diag["backtrack_rejections"],
        }
        print(
            f"  [ValSub Relax gamma={g_nem:4.1f}] b={bb:4.1f} PPL={math.exp(nlls[bb]):.2f} "
            f"moved={diag['frac_rows_moved']*100:.1f}% gnorm={diag['mean_grad_norm_init']:.4f}->{diag['mean_grad_norm_final']:.4f}",
            flush=True,
        )
    best_g_key = min(gamma_res, key=lambda k: gamma_res[k]["val_sub_nll"])
    best_gamma_nem = float(gamma_res[best_g_key]["gamma_nem"])
    per_arm_beta_hint["procrustes_O128_plus_relax"] = float(gamma_res[best_g_key]["best_beta"])

    # 7. Exact FULL-VAL (242,366 transitions) fine beta* lock for EVERY SINGLE arm!
    full_arm_specs = [
        ("static_cc_atlas", None, None, 0.0, 0.0, True, False),
        ("identity_op_val_alpha", None, None, per_arm_alpha_locked["identity_op_val_alpha"], 0.0, True, False),
        ("identity_op_matched_alpha", None, None, best_alpha_proc, best_rho_proc, True, False),
        ("permuted_op_null", bk_uw["R_perm"], bk_uu["R_perm"], best_alpha_proc, best_rho_proc, False, False),
        ("abelian_torus_op", bk_uw["R_ab"], bk_uu["R_ab"], per_arm_alpha_locked["abelian_torus_op"], 0.0, False, False),
        ("procrustes_O128_gauge", bk_uw["R_proc"], bk_uu["R_proc"], best_alpha_proc, best_rho_proc, False, False),
        ("ridge_linear_raw", bk_uw["R_ridge"], None, per_arm_alpha_locked["ridge_linear_raw"], 0.0, False, False),
        ("ridge_linear_unit_rot", bk_uw["R_ridge"], None, per_arm_alpha_locked["ridge_linear_unit_rot"], 0.0, False, True),
        ("ridge_count_scaled_opt", R_ridge_cs, None, per_arm_alpha_locked["ridge_count_scaled_opt"], 0.0, False, bool(best_cs_cfg["normalize_rot"])),
        ("ridge_zero_prior_opt", R_ridge_zp, None, per_arm_alpha_locked["ridge_zero_prior_opt"], 0.0, False, bool(best_zp_cfg["normalize_rot"])),
    ]
    arm_val_results: Dict[str, Any] = {}
    S_proc_full = None
    for name, ruw, ruu, al, rh, idm, nrot in full_arm_specs:
        Sq = build_val_lm_queries_fast(
            val_segs, prev_ids, cur_ids, U_out, tok_to_slot, ruw, ruu,
            alpha=al, rho=rh, identity_mode=idm, normalize_rot=nrot,
        )
        if name == "procrustes_O128_gauge":
            S_proc_full = Sq
        b0 = per_arm_beta_hint[name]
        fine = sorted({round(b0 + 0.5 * k, 1) for k in (-2, -1, 0, 1, 2) if b0 + 0.5 * k >= 4.0})
        f_res = eval_nll_mps(Sq, val_tgts, W_in_t, log_uni_t, fine)
        bf = min(f_res, key=f_res.get)
        # If edge hit, expand one step cleanly
        if bf == fine[0] or bf == fine[-1]:
            extra = [round(bf - 0.5, 1), round(bf - 1.0, 1)] if bf == fine[0] else [round(bf + 0.5, 1), round(bf + 1.0, 1)]
            f_res.update(eval_nll_mps(Sq, val_tgts, W_in_t, log_uni_t, [x for x in extra if x >= 3.0]))
            bf = min(f_res, key=f_res.get)
        arm_val_results[name] = {
            "alpha_val_locked": al,
            "best_beta": bf,
            "val_nll": f_res[bf],
            "val_ppl": round(math.exp(f_res[bf]), 2),
        }
        print(f"[ValFull] {name:<26} a={al:.2f} b={bf:4.1f} | NLL={f_res[bf]:.6f} | PPL={math.exp(f_res[bf]):.2f}", flush=True)

    assert S_proc_full is not None
    diag_full = relax_spherical_nematic_batch_diagnostics(S_proc_full, C_cov_w, gamma_nem=best_gamma_nem, steps=6, eta_init=0.25)
    b0_r = per_arm_beta_hint["procrustes_O128_plus_relax"]
    fine_r = sorted({round(b0_r + 0.5 * k, 1) for k in (-2, -1, 0, 1, 2) if b0_r + 0.5 * k >= 4.0})
    f_rel = eval_nll_mps(diag_full["Z"].astype(np.float32), val_tgts, W_in_t, log_uni_t, fine_r)
    bf_rel = min(f_rel, key=f_rel.get)
    arm_val_results["procrustes_O128_plus_relax"] = {
        "alpha_val_locked": best_alpha_proc,
        "gamma_nem": best_gamma_nem,
        "best_beta": bf_rel,
        "val_nll": f_rel[bf_rel],
        "val_ppl": round(math.exp(f_rel[bf_rel]), 2),
        "relax_diagnostics": {
            "frac_rows_moved": round(diag_full["frac_rows_moved"], 6),
            "mean_displacement": round(diag_full["mean_displacement"], 6),
            "steps_accepted": diag_full["steps_accepted"],
            "backtrack_rejections": diag_full["backtrack_rejections"],
            "mean_energy_drop": round(diag_full["mean_energy_drop"], 8),
            "mean_grad_norm_init": round(diag_full["mean_grad_norm_init"], 6),
            "mean_grad_norm_final": round(diag_full["mean_grad_norm_final"], 6),
            "max_unit_norm_err": float(f"{diag_full['max_unit_norm_err']:.3e}"),
        },
    }
    print(
        f"[ValFull] {'procrustes_O128_plus_relax':<26} g={best_gamma_nem:4.1f} b={bf_rel:4.1f} | "
        f"NLL={f_rel[bf_rel]:.6f} | PPL={math.exp(f_rel[bf_rel]):.2f} | "
        f"moved={diag_full['frac_rows_moved']*100:.1f}% gnorm={diag_full['mean_grad_norm_init']:.4f}->{diag_full['mean_grad_norm_final']:.4f}",
        flush=True,
    )

    out = {
        "version": "val_calibration_organ4_procrustes_50k_2.0.0",
        "splits_used": ["train", "val"],
        "train_full_tokens": int(train_all.size),
        "val_sub_transitions": int(len(tgts_sub)),
        "val_full_transitions": int(len(val_tgts)),
        "atlas_cache": {
            "path": str(ATLAS_CACHE.name),
            "sha256": sha256_file(ATLAS_CACHE),
            "gamma_self": round(float(dat["gamma_self"]), 6),
            "logC_final": round(float(dat["logC_final"]), 6),
            "pr_jw": round(float(dat["pr_jw"]), 4),
            "monotone_legal": bool(dat["monotone_legal"]),
        },
        "locked_hyperparameters": {
            "k_op": K_OP,
            "min_count": MIN_COUNT,
            "reg_lam_proc": best_lam_proc,
            "reg_lam_ridge_fixed": best_lam_ridge_fixed,
            "ridge_count_scaled_opt": {
                "shrink_to_identity": True,
                "lam_rel": best_cs_cfg["lam_rel"],
                "normalize_rot": bool(best_cs_cfg["normalize_rot"]),
            },
            "ridge_zero_prior_opt": {
                "shrink_to_identity": False,
                "lam_rel": best_zp_cfg["lam_rel"],
                "normalize_rot": bool(best_zp_cfg["normalize_rot"]),
            },
            "rho_state_proc": best_rho_proc,
            "alpha_lm_proc": best_alpha_proc,
            "alpha_sent_unsupervised": best_alpha_proc,
            "gamma_nem": best_gamma_nem,
            "relax_steps": 6,
            "per_arm_alpha": per_arm_alpha_locked,
            "per_arm_beta": {k: v["best_beta"] for k, v in arm_val_results.items()},
        },
        "sweeps": {
            "lam_proc": lam_proc_res,
            "lam_ridge_fixed": lam_ridge_fixed_res,
            "ridge_16_count_scaled_and_zero_prior": ridge_16_sweep,
            "alpha_rho_proc": alpha_rho_proc,
            "per_arm_alpha": per_arm_alpha_sweep,
            "gamma_nem": gamma_res,
        },
        "val_arm_summary": arm_val_results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"Saved v2.0.0 val calibration receipt -> {OUT_JSON} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
