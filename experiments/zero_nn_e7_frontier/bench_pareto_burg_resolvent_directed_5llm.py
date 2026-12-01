#!/usr/bin/env python3
"""
Overnight Pillar 1 (v2 — Fable 5.2 P1-3 / P1-4 / P1-5 / P1-8 / P2-7 / P2-10 / P2-14 Closed)
Spectral Lohe–Nyström–Resolvent & Product-Sphere Pareto Frontier Across ALL 5 Real 7B–9B LLMs
==============================================================================================
Single-thread pinned BLAS driver fixing every Fable 5.2 finding:
  - P1-3: Explicit inductive isolation gate (`tr_drift == 0.0`, `other_te_drift == 0.0`)
          asserted across ALL 5 solver families (Nyström, Nematic, Burg, Resolvent, Heat Kernel)!
  - P1-4: Applies exact fail-closed banlist (`fc_phrases`, `fc_stems`, `fc_re`, subject self-ban)
          to directed Wikipedia hyperlinks `A_out / A_in` and persists exact edge counts in JSON!
  - P1-5: Separates `val_shared` (`n = 241`) and `legacy_test_shared` (`n = 388`) (plus combined `629`
          for reference vs Paper A); selects best config per family strictly on `val_shared`, then
          reports `legacy_test_shared` with object-cluster-paired bootstrap 95% CIs!
  - P1-8: Computes `LLM-to-LLM` mean PR and uniformity dynamically (zero hardcoded literals!).
  - P2-7: Logs `train_steps` and `train_max_step` convergence status for Lohe & Burg solvers.

Outputs: `experiments/zero_nn_e7_frontier/results_pareto_burg_resolvent_5llm.json`
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.linalg import eigh

E7_ROOT = Path(__file__).resolve().parent
E6_ROOT = E7_ROOT.parent / "zero_nn_platonic_plm"
PM_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(E6_ROOT))
sys.path.insert(0, str(E7_ROOT.parent / "platonic_centroid_causal"))
sys.path.insert(0, str(PM_ROOT))

import build_e6_v4_manifolds as bv4  # type: ignore
import build_zero_nn_manifolds as bzm  # type: ignore
import run_e6_step0_forensics as s0  # type: ignore
import run_platonic_centroid_causal as study  # type: ignore
from zero_nn import (
    FrozenLoheBath,
    insert_online_burg_lohe,
    insert_online_frozen_bath,
    insert_online_nystrom,
    participation_ratio,
    solve_burg_logdet_lohe,
    solve_nematic_lohe,
    solve_tikhonov_heat_kernel,
    solve_tikhonov_resolvent,
    water_filling_diagnostics,
)


def row_l2(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return np.where(n > 1e-12, X / np.maximum(n, 1e-12), 0.0)


def solve_nematic_det_row_stop(
    Kt_tt: np.ndarray,
    Kt_at: np.ndarray,
    dim: int = 256,
    gamma_nem: float = 10.0,
    gamma_mean: float = 0.5,
    train_steps: int = 600,
    query_steps: int = 200,
    dt: float = 0.25,
    tol: float = 1e-4,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Nematic Lohe with strictly row-wise query stopping and explicit convergence logging (P2-7)."""
    n_tr = Kt_tt.shape[0]
    rng = np.random.default_rng(seed)
    Z_tr = row_l2(rng.standard_normal((n_tr, dim)))
    tr_run, tr_max = 0, 1.0
    for st in range(train_steps):
        C = (Z_tr.T @ Z_tr) / float(n_tr)
        m = Z_tr.mean(axis=0, keepdims=True)
        G = (Kt_tt @ Z_tr) - gamma_nem * (Z_tr @ C) - gamma_mean * m
        V = G - np.sum(G * Z_tr, axis=1, keepdims=True) * Z_tr
        Zn = row_l2(Z_tr + dt * V)
        tr_max = float(np.linalg.norm(Zn - Z_tr, axis=1).max())
        Z_tr = Zn
        tr_run = st + 1
        if tr_max < tol and st >= 30:
            break
    C_tr = (Z_tr.T @ Z_tr) / float(n_tr)
    m_tr = Z_tr.mean(axis=0, keepdims=True)
    att = Kt_at @ Z_tr
    iso = np.linalg.norm(att, axis=1) < 1e-12
    Z_all = row_l2(att)
    active = ~iso
    for st in range(query_steps):
        if not np.any(active):
            break
        G = att - gamma_nem * (Z_all @ C_tr) - gamma_mean * m_tr
        V = G - np.sum(G * Z_all, axis=1, keepdims=True) * Z_all
        Zn = row_l2(Z_all + dt * V)
        rd = np.linalg.norm(Zn - Z_all, axis=1)
        Z_all = np.where(active[:, None], Zn, Z_all)
        if st >= 20:
            active = active & (rd >= tol)
    Z_all[iso] = 0.0
    return Z_all, {
        "train_steps": tr_run,
        "train_max_step": round(tr_max, 6),
        "train_converged": bool(tr_max < tol),
    }


def solve_tikh_nys_t00(Kt_tt: np.ndarray, Kt_at: np.ndarray, dim: int = 256, eta: float = 0.05) -> np.ndarray:
    Kt_sym = 0.5 * (Kt_tt + Kt_tt.T)
    n_tr = Kt_sym.shape[0]
    start = 1 if n_tr > dim + 2 else 0
    d_eff = min(dim, n_tr - start)
    evals, evecs = eigh(Kt_sym, subset_by_index=[n_tr - (d_eff + start), n_tr - 1])
    evals = evals[::-1]
    evecs = evecs[:, ::-1]
    if start == 1 and evals[0] <= 0.999:
        start = 0
    lam = evals[start : start + d_eff]
    U = evecs[:, start : start + d_eff]
    pos_mask = lam > 0.0
    w_op = np.where(pos_mask, 1.0 / (np.maximum(lam, 0.0) + eta), 0.0)
    return row_l2((Kt_at @ U) * w_op[None, :])


def verify_all_solver_families_isolation(Kt_tt: np.ndarray, Kt_at: np.ndarray, n_tr: int) -> Dict[str, Any]:
    """P1-3: Assert exact 0.0 train & inter-query drift across ALL 5 solver families."""
    Kt_pert = Kt_at.copy()
    Kt_pert[n_tr] = np.roll(Kt_pert[n_tr], 11) * 0.5

    def _chk(name: str, Z0: np.ndarray, Z1: np.ndarray) -> Dict[str, float]:
        tr_d = float(np.max(np.abs(Z0[:n_tr] - Z1[:n_tr])))
        oth_d = float(np.max(np.abs(Z0[n_tr + 1 :] - Z1[n_tr + 1 :])))
        te0_d = float(np.max(np.abs(Z0[n_tr] - Z1[n_tr])))
        assert tr_d == 0.0 and oth_d == 0.0 and te0_d > 1e-4, f"{name} isolation failed: {tr_d}, {oth_d}, {te0_d}"
        return {"tr_drift": tr_d, "other_te_drift": oth_d, "pert_te0_diff": round(te0_d, 5)}

    out = {}
    out["nystrom"] = _chk(
        "nystrom",
        bv4.inductive_nystrom_sym_loo(Kt_tt, Kt_at, D=64, diffusion_t=0.5),
        bv4.inductive_nystrom_sym_loo(Kt_tt, Kt_pert, D=64, diffusion_t=0.5),
    )
    Z_n0, _ = solve_nematic_det_row_stop(Kt_tt, Kt_at, dim=64, gamma_nem=10.0, train_steps=100, seed=42)
    Z_n1, _ = solve_nematic_det_row_stop(Kt_tt, Kt_pert, dim=64, gamma_nem=10.0, train_steps=100, seed=42)
    out["nematic_lohe"] = _chk("nematic_lohe", Z_n0, Z_n1)

    Z_b0, bath_b0, _ = solve_burg_logdet_lohe(Kt_tt, Kt_at, dim=64, alpha=1.0, steps=100, seed=42)
    Z_b1 = insert_online_burg_lohe(Kt_pert, bath_b0)
    out["burg_lohe"] = _chk("burg_lohe", Z_b0, Z_b1)

    Z_r0, _ = solve_tikhonov_resolvent(Kt_tt, Kt_at, dim=64, delta=0.5, eta=0.05)
    Z_r1, _ = solve_tikhonov_resolvent(Kt_tt, Kt_pert, dim=64, delta=0.5, eta=0.05)
    out["tikh_resolvent"] = _chk("tikh_resolvent", Z_r0, Z_r1)

    Z_h0, _ = solve_tikhonov_heat_kernel(Kt_tt, Kt_at, dim=64, beta=1.0, eta=0.05)
    Z_h1, _ = solve_tikhonov_heat_kernel(Kt_tt, Kt_pert, dim=64, beta=1.0, eta=0.05)
    out["tikh_heat_kernel"] = _chk("tikh_heat_kernel", Z_h0, Z_h1)
    out["all_5_families_pass"] = True
    return out


def eval_5llms_split(
    Z_all: np.ndarray,
    Kt_tt: np.ndarray,
    n_tr: int,
    n_va: int,
    H_list: List[Tuple[str, np.ndarray]],
    D_proj: int = 192,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluates separately on val (n_va=241), test (n_leg=388), and combined (629)."""
    Z_tr = row_l2(Z_all[:n_tr].astype(np.float64))
    Z_va = row_l2(Z_all[n_tr : n_tr + n_va].astype(np.float64))
    Z_te = row_l2(Z_all[n_tr + n_va :].astype(np.float64))
    Z_ho = row_l2(Z_all[n_tr:].astype(np.float64))

    S = Z_tr @ Z_tr.T
    D2 = np.maximum(2.0 - 2.0 * S, 0.0)
    unif = float(np.log(np.mean(np.exp(-2.0 * D2[~np.eye(n_tr, dtype=bool)]))))
    sv = np.linalg.svd(Z_tr - Z_tr.mean(axis=0, keepdims=True), compute_uv=False)
    p = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-12)
    pr = float(1.0 / np.sum(p ** 2))

    def _score_subset(Z_sub: np.ndarray, sl: slice) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
        n_s = len(Z_sub)
        t1_mat = np.zeros((len(H_list), n_s))
        t10_mat = np.zeros((len(H_list), n_s))
        cos_l, mrr_l = [], []
        for mi, (_, H) in enumerate(H_list):
            mp = study.fit_procrustes_map(Z_tr, H[:n_tr], D=D_proj)
            Hp = mp.transform(Z_sub, mode="global_s")
            mu = H[:n_tr].mean(axis=0, keepdims=True)
            C = row_l2(Hp - mu) @ row_l2(H[sl] - mu).T
            diag = np.diag(C)
            ranks = np.sum(C > diag[:, None], axis=1) + 1
            cos_l.append(float(diag.mean()))
            t1_mat[mi] = (ranks == 1).astype(np.float64)
            t10_mat[mi] = (ranks <= 10).astype(np.float64)
            mrr_l.append(float(np.mean(1.0 / ranks)))
        return (
            {
                "cos": round(float(np.mean(cos_l)), 4),
                "top1": round(float(t1_mat.mean()), 4),
                "top10": round(float(t10_mat.mean()), 4),
                "mrr": round(float(np.mean(mrr_l)), 4),
            },
            t1_mat.mean(axis=0),
            t10_mat.mean(axis=0),
        )

    m_va, _, _ = _score_subset(Z_va, slice(n_tr, n_tr + n_va))
    m_te, te_t1_ent, te_t10_ent = _score_subset(Z_te, slice(n_tr + n_va, None))
    m_ho, _, _ = _score_subset(Z_ho, slice(n_tr, None))
    return (
        {
            "PR_train": round(pr, 2),
            "uniformity_t2": round(unif, 4),
            "val_241": m_va,
            "test_388": m_te,
            "combined_629": m_ho,
        },
        te_t1_ent,
        te_t10_ent,
    )


def cluster_paired_ci(a: np.ndarray, b: np.ndarray, clusters: List[str], n_boot: int = 10000, seed: int = 42) -> Dict[str, Any]:
    uniq = sorted(set(clusters))
    c_idx = [np.array([i for i, c in enumerate(clusters) if c == u], dtype=np.int64) for u in uniq]
    w = np.array([len(ix) for ix in c_idx], dtype=np.float64)
    w /= w.sum()
    da = np.array([float(a[ix].mean()) for ix in c_idx])
    db = np.array([float(b[ix].mean()) for ix in c_idx])
    diff_c = da - db
    obs = float(np.sum(w * diff_c))

    rng_b = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    C = len(uniq)
    for bi in range(n_boot):
        sel = rng_b.integers(0, C, size=C)
        wb = w[sel]; wb /= wb.sum()
        boots[bi] = float(np.sum(wb * diff_c[sel]))

    rng_p = np.random.default_rng(seed + 10007)
    signs = rng_p.choice([-1.0, 1.0], size=(n_boot, C))
    perms = (signs * (w[None, :] * diff_c[None, :])).sum(axis=1)
    p_two = float((1 + np.sum(np.abs(perms) >= abs(obs))) / (n_boot + 1))
    return {
        "n_clusters": C,
        "mean_a": round(float(a.mean()), 4),
        "mean_b": round(float(b.mean()), 4),
        "diff_pp": round(obs * 100, 2),
        "ci95_pp": [round(float(np.quantile(boots, 0.025)) * 100, 2), round(float(np.quantile(boots, 0.975)) * 100, 2)],
        "p_two_sided_cluster": round(p_two, 6),
    }


def build_fail_closed_directed_bipartite(
    Kt_wk_tt: np.ndarray,
    Kt_wk_at: np.ndarray,
    Kt_wd_tt: np.ndarray,
    Kt_wd_at: np.ndarray,
    wiki_all: Dict[str, Any],
    items_sub: List[Dict[str, Any]],
    n_tr: int,
    fc_phrases: set,
    fc_stems: set,
    fc_re: Any,
    dim: int = 256,
    eta: float = 0.05,
    power: float = 0.5,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """P1-4 closed: applies the EXACT fail-closed banlist to directed Wikipedia hyperlinks."""
    N_sub = len(items_sub)
    tr_subjs = {items_sub[i]["subject"].lower(): i for i in range(n_tr)}
    all_subjs = {items_sub[i]["subject"].lower(): i for i in range(N_sub)}

    def _link_allowed(lk: str, src_subj: str) -> bool:
        folded = s0.ascii_fold(lk)
        if not folded or folded == s0.ascii_fold(src_subj):
            return False
        if folded in fc_phrases or (fc_re is not None and fc_re.search(folded)):
            return False
        if any(s0.simple_stem(w) in fc_stems for w in re.findall(r"[a-z]{4,}", folded)):
            return False
        return True

    A_out = np.zeros((N_sub, n_tr), dtype=np.float64)
    A_in = np.zeros((N_sub, n_tr), dtype=np.float64)
    raw_out_cnt, fc_out_cnt, fc_in_cnt = 0, 0, 0

    for i, it in enumerate(items_sub):
        subj = it["subject"]
        for lk in wiki_all.get(subj, {}).get("links", []):
            j = tr_subjs.get(lk.lower())
            if j is not None and j != i:
                raw_out_cnt += 1
                if _link_allowed(lk, subj):
                    A_out[i, j] = 1.0
                    fc_out_cnt += 1
    for j in range(n_tr):
        subj_j = items_sub[j]["subject"]
        for lk in wiki_all.get(subj_j, {}).get("links", []):
            i = all_subjs.get(lk.lower())
            if i is not None and i != j and _link_allowed(lk, subj_j):
                A_in[i, j] = 1.0
                fc_in_cnt += 1

    def _rn(A: np.ndarray) -> np.ndarray:
        return A / np.sqrt(np.maximum(A.sum(axis=1, keepdims=True), 1.0))

    M_dir_tt = 0.5 * (Kt_wk_tt @ Kt_wd_tt) + 0.5 * (_rn(A_out[:n_tr]) @ _rn(A_in[:n_tr]).T)
    M_out_at = 0.5 * (Kt_wk_at @ Kt_wd_tt) + 0.5 * (_rn(A_out) @ _rn(A_in[:n_tr]).T)
    M_in_at = 0.5 * (Kt_wd_at @ Kt_wk_tt) + 0.5 * (_rn(A_in) @ _rn(A_out[:n_tr]).T)

    r = min(dim // 2, n_tr - 2)
    U, s, Vt = np.linalg.svd(M_dir_tt, full_matrices=False)
    U_r, V_r, s_r = U[:, :r], Vt[:r, :].T, s[:r]
    w = np.power(np.maximum(s_r, 1e-12), power) / (s_r + eta)
    Z_L = row_l2((M_out_at @ V_r) * w[None, :])
    Z_R = row_l2((M_in_at @ U_r) * w[None, :])
    E = np.hstack([Z_L, Z_R]) / np.sqrt(2.0)

    pr_l, pr_r, pr_e = participation_ratio(Z_L[:n_tr]), participation_ratio(Z_R[:n_tr]), participation_ratio(E[:n_tr])
    return E, {
        "raw_out_edges_to_train": int(raw_out_cnt),
        "fail_closed_out_edges_to_train": int(fc_out_cnt),
        "fail_closed_in_edges_from_train": int(fc_in_cnt),
        "fail_closed_train_train_edges": int(A_out[:n_tr].sum()),
        "frac_ho_with_fc_out_link": round(float((A_out[n_tr:].sum(axis=1) > 0).mean()), 4),
        "pr_left": round(pr_l, 2),
        "pr_right": round(pr_r, 2),
        "pr_product": round(pr_e, 2),
    }


def main() -> None:
    t_all = time.perf_counter()
    cache = E6_ROOT / "cache"
    ds = json.load(open(cache / "v4_unified_dataset.json"))
    items = ds["items"]
    n_tr, n_va, n_leg = ds["n_train"], ds["n_val"], ds["n_legacy_test"]
    N_sub = n_tr + n_va + n_leg

    wiki_all = dict(json.load(open(cache / "wikipedia_raw.json")))
    wd_all = dict(json.load(open(cache / "wikidata_raw.json")))
    val_labels = dict(json.load(open(cache / "wikidata_value_labels.json")))
    fc_phrases, fc_stems = s0.build_train_only_banlist(items, list(range(n_tr)))
    fc_re = bzm.compile_ban_regex(fc_phrases)

    feats_wk, feats_wd = [], []
    for it in items[:N_sub]:
        subj = it["subject"]
        wrec = wiki_all.get(subj, {})
        qid = it.get("qid") or wrec.get("qid")
        claims = wd_all.get(qid, {}).get("claims", {}) if qid else {}
        feats_wk.append(
            s0.tokenize_wiki_fail_closed(
                wrec.get("extract", ""), wrec.get("categories", []), wrec.get("links", []), subj, fc_phrases, fc_stems, fc_re
            )
        )
        f_wd = []
        for p_k, vs in claims.items():
            if p_k in s0.FAIL_CLOSED_WD_PROPS:
                continue
            for v in vs:
                if v.startswith("Q") and v[1:].isdigit():
                    vl = s0.ascii_fold(val_labels.get(v, ""))
                    if not vl:
                        continue
                    if vl in fc_phrases or (fc_re is not None and fc_re.search(vl)):
                        continue
                    if any(s0.simple_stem(w) in fc_stems for w in re.findall(r"[a-z]{4,}", vl)):
                        continue
                f_wd.append(f"WD:{p_k}={v}")
                if v != "Q5":
                    f_wd.append(f"VAL:{v}")
        feats_wd.append(f_wd)

    Kt_wk_tt, Kt_wk_at, _ = bv4.build_train_only_blocks_sym_loo(feats_wk, n_tr)
    Kt_wd_tt, Kt_wd_at, _ = bv4.build_train_only_blocks_sym_loo(feats_wd, n_tr)
    Kt_tt, Kt_at = bv4.fuse_blocks(Kt_wk_tt, Kt_wk_at, Kt_wd_tt, Kt_wd_at)

    wf = water_filling_diagnostics(Kt_tt, gamma=10.0, dim=256)
    iso_gate = verify_all_solver_families_isolation(Kt_tt, Kt_at, n_tr)
    print(f"CI Gate T_iso_all_5_families PASS | gamma_Nys={wf['gamma_nys']:.2f} (top256={wf['gamma_nys_top_dim']:.2f}, n_pos={int(wf['n_pos_eigs'])})", flush=True)

    act = np.load(cache / "e6_canonical_activations.npz")
    eid_to_pos = {e: p for p, e in enumerate(act["eval_ids"].tolist())}
    leg_pos = [eid_to_pos[items[i]["legacy_id"]] for i in range(N_sub)]
    H_list = [
        (m, act[hk][leg_pos].astype(np.float64))
        for m, hk in [
            ("llama3_8b", "H_llama3_8b_L7"),
            ("qwen25_7b", "H_qwen25_7b_L8"),
            ("gemma2_9b", "H_gemma2_9b_L12"),
            ("mistral_7b", "H_mistral_7b_L9"),
            ("falcon3_7b", "H_falcon3_7b_L6"),
        ]
    ]

    results: Dict[str, Any] = {
        "version": "pareto_burg_resolvent_5llm_2.0.0",
        "single_thread_pinned": True,
        "inductive_isolation_gate": iso_gate,
        "water_filling_world_graph": wf,
        "solvers": {},
    }
    te_t1_by_arm: Dict[str, np.ndarray] = {}
    te_t10_by_arm: Dict[str, np.ndarray] = {}

    def _run(name: str, family: str, Z: np.ndarray, dt: float, extra: Dict[str, Any] | None = None) -> None:
        m, te_t1, te_t10 = eval_5llms_split(Z, Kt_tt, n_tr, n_va, H_list, D_proj=192)
        m["family"] = family
        m["solve_sec"] = round(dt, 3)
        if extra:
            m.update(extra)
        results["solvers"][name] = m
        te_t1_by_arm[name] = te_t1
        te_t10_by_arm[name] = te_t10
        print(
            f"{name:34s} | PR={m['PR_train']:5.1f} | valT10={m['val_241']['top10']*100:5.1f}% | "
            f"testT1={m['test_388']['top1']*100:5.1f}% testT10={m['test_388']['top10']*100:5.1f}% | combT10={m['combined_629']['top10']*100:5.1f}%",
            flush=True,
        )

    t0 = time.perf_counter(); Z = bv4.inductive_nystrom_sym_loo(Kt_tt, Kt_at, D=256, diffusion_t=0.5); _run("nystrom_t=0.5", "nystrom", Z, time.perf_counter() - t0)
    t0 = time.perf_counter(); Z = solve_tikh_nys_t00(Kt_tt, Kt_at, dim=256, eta=0.05); _run("tikh_nys_t=0.0", "nystrom", Z, time.perf_counter() - t0)

    for g in (10.0, 40.0, wf["gamma_nys"]):
        lbl = f"nematic_lohe_auto_g={g:.1f}" if abs(g - wf["gamma_nys"]) < 1e-6 else f"nematic_lohe_g={int(g)}"
        t0 = time.perf_counter(); Z, ninfo = solve_nematic_det_row_stop(Kt_tt, Kt_at, dim=256, gamma_nem=g, seed=42)
        _run(lbl, "nematic_lohe", Z, time.perf_counter() - t0, ninfo)

    for alpha in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0):
        t0 = time.perf_counter(); Z, _, bi = solve_burg_logdet_lohe(Kt_tt, Kt_at, dim=256, alpha=alpha, steps=500, seed=42)
        _run(f"burg_logdet_lohe_a={alpha}", "burg_lohe", Z, time.perf_counter() - t0, {"energy_delta": round(bi["energy_delta"], 5), "train_steps": int(bi["train_steps"])})

    for delta in (0.05, 0.15, 0.3, 0.5, 1.0, 2.0):
        t0 = time.perf_counter(); Z, _ = solve_tikhonov_resolvent(Kt_tt, Kt_at, dim=256, delta=delta, eta=0.05)
        _run(f"tikh_resolvent_d={delta}", "resolvent", Z, time.perf_counter() - t0)

    for beta in (0.5, 1.0, 2.0, 4.0, 8.0):
        t0 = time.perf_counter(); Z, _ = solve_tikhonov_heat_kernel(Kt_tt, Kt_at, dim=256, beta=beta, eta=0.05)
        _run(f"tikh_heat_kernel_b={beta}", "heat_kernel", Z, time.perf_counter() - t0)

    t0 = time.perf_counter()
    Z_wk_b, _, _ = solve_burg_logdet_lohe(Kt_wk_tt, Kt_wk_at, dim=128, alpha=1.0, steps=500, seed=42)
    Z_wd_b, _, _ = solve_burg_logdet_lohe(Kt_wd_tt, Kt_wd_at, dim=128, alpha=1.0, steps=500, seed=43)
    _run("product_sphere_wk_x_wd_burg_a1", "product_sphere", np.hstack([Z_wk_b, Z_wd_b]) / np.sqrt(2.0), time.perf_counter() - t0)

    t0 = time.perf_counter()
    E_jw, jw_info = build_fail_closed_directed_bipartite(Kt_wk_tt, Kt_wk_at, Kt_wd_tt, Kt_wd_at, wiki_all, items[:N_sub], n_tr, fc_phrases, fc_stems, fc_re, dim=256)
    _run("jordan_wielandt_dir_fc", "directed_jw", E_jw, time.perf_counter() - t0, jw_info)

    for emb_key in ("emb_bge_large_E_context", "emb_e5_large_E_context"):
        if emb_key in act:
            _run(f"REF_neural_{emb_key}", "ref_neural", row_l2(act[emb_key][leg_pos].astype(np.float64)), 0.0)

    # P1-5: Val-selected winner per solver family, evaluated on legacy_test_388 with object-cluster paired CIs!
    test_objs = [items[i]["object"] for i in range(n_tr + n_va, N_sub)]
    val_selected: Dict[str, str] = {}
    for fam in ("nystrom", "nematic_lohe", "burg_lohe", "resolvent", "heat_kernel"):
        cands = [k for k, v in results["solvers"].items() if v["family"] == fam]
        val_selected[fam] = max(cands, key=lambda k: results["solvers"][k]["val_241"]["top10"])

    base_arm = "nystrom_t=0.5"
    val_sel_test_contrasts = {}
    for fam, arm in val_selected.items():
        if arm != base_arm:
            val_sel_test_contrasts[f"{arm}_vs_{base_arm}_test388_top10"] = cluster_paired_ci(
                te_t10_by_arm[arm], te_t10_by_arm[base_arm], test_objs, seed=101 + len(val_sel_test_contrasts)
            )
            val_sel_test_contrasts[f"{arm}_vs_{base_arm}_test388_top1"] = cluster_paired_ci(
                te_t1_by_arm[arm], te_t1_by_arm[base_arm], test_objs, seed=201 + len(val_sel_test_contrasts)
            )
    results["val_selected_per_family"] = val_selected
    results["val_selected_test388_cluster_contrasts"] = val_sel_test_contrasts

    # P1-8: Dynamically compute real 5-LLM PR, uniformity, and 20-pair cross-LLM ceiling (no hardcoded literals!)
    llm_prs, llm_unifs = [], []
    for _, H in H_list:
        H_tr = row_l2(H[:n_tr] - H[:n_tr].mean(axis=0, keepdims=True))
        sv = np.linalg.svd(H_tr, compute_uv=False)
        p = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-12)
        llm_prs.append(float(1.0 / np.sum(p ** 2)))
        D2 = np.maximum(2.0 - 2.0 * (H_tr @ H_tr.T), 0.0)
        llm_unifs.append(float(np.log(np.mean(np.exp(-2.0 * D2[~np.eye(n_tr, dtype=bool)])))))

    c_cos, c_t1, c_t10, c_mrr = [], [], [], []
    for i in range(len(H_list)):
        for j in range(len(H_list)):
            if i == j:
                continue
            Ha, Hb = H_list[i][1], H_list[j][1]
            mp = study.fit_procrustes_map(Ha[:n_tr], Hb[:n_tr], D=192)
            Hp = mp.transform(Ha[n_tr:], mode="global_s")
            mu = Hb[:n_tr].mean(axis=0, keepdims=True)
            C = row_l2(Hp - mu) @ row_l2(Hb[n_tr:] - mu).T
            diag = np.diag(C)
            ranks = np.sum(C > diag[:, None], axis=1) + 1
            c_cos.append(float(diag.mean())); c_t1.append(float(np.mean(ranks == 1)))
            c_t10.append(float(np.mean(ranks <= 10))); c_mrr.append(float(np.mean(1.0 / ranks)))
    results["reference_LLM_to_LLM_20pairs"] = {
        "mean_llm_PR_train": round(float(np.mean(llm_prs)), 2),
        "mean_llm_uniformity_t2": round(float(np.mean(llm_unifs)), 4),
        "combined_629": {
            "cos": round(float(np.mean(c_cos)), 4),
            "top1": round(float(np.mean(c_t1)), 4),
            "top10": round(float(np.mean(c_t10)), 4),
            "mrr": round(float(np.mean(c_mrr)), 4),
        },
    }
    results["total_elapsed_s"] = round(time.perf_counter() - t_all, 1)
    out_p = E7_ROOT / "results_pareto_burg_resolvent_5llm.json"
    out_p.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nVal-selected winners: {val_selected}", flush=True)
    for k, v in val_sel_test_contrasts.items():
        print(f"  {k:48s}: Δ={v['diff_pp']:+5.2f} pp, CI={v['ci95_pp']}, p_cluster_2s={v['p_two_sided_cluster']:.4f}", flush=True)
    print(f"Saved -> {out_p} ({results['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
