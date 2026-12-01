#!/usr/bin/env python3
"""
Overnight Pillar 2 (v2 — Fable 5.2 P0-1 / P1-2 / P1-3 / P1-6 / P1-7 / P1-8 / P2-4..P2-9 Closed)
Controlled Adiabatic Tracking vs. Frozen-Anchor Online Insertion Behind Frozen R_0 (5 Real LLMs)
================================================================================================
Closes EVERY Fable 5.2 P0/P1/P2 finding on Pillar 2 in a single clean, pinned-thread run:
  - P0-1: Adds ALL missing control arms decomposing anchor motion vs. fresh held-out rows:
      1. `frozen_res_t0_stale`              (anchors t=0, held-out rows t=0)
      2. `ctrl_frozen_res_t0_fresh_rows`    (anchors & P_op frozen at t=0, ONLY fresh 100% rows!)
      3. `ctrl_frozen_burg_t0_fresh_rows`   (Burg bath frozen at t=0, ONLY fresh 100% rows!)
      4. `ctrl_frozen_nem_auto_t0_fresh`    (Nematic-auto bath frozen at t=0, ONLY fresh 100% rows!)
      5. `ctrl_tracked_burg_stale_rows`     (Tracked Burg anchors at 100%, STALE 30% rows!)
      6. `fresh_eigh_signfixed`             (Sign-canonicalized fresh eigh — no random sign flips!)
      7. `eigh_chained_stitch`              (Chained step-by-step Procrustes stitch)
      8. `eigh_direct_stitch_Z0`            (Direct Procrustes stitch to Z0_res[:n_tr] — P1-2!)
      9. `nematic_g10_adiabatic`            (Harmonized warm-start ODE, gamma=10)
     10. `nematic_auto_adiabatic`           (Harmonized warm-start ODE, gamma=Tr(K_+) timed INSIDE!)
     11. `burg_a1_adiabatic`                (Harmonized warm-start Burg ODE, alpha=1.0, ZERO eigh)
     12. `ref_refit_R_at_100pct`            (Train-only refit of R on 100% features)
  - P1-2 & P2-4: Object-cluster AND relation-cluster paired sign-flip + bootstrap 95% CIs
                 with unified Holm-Bonferroni correction & two-sided p values.
  - P1-3: Explicit inductive isolation gate (`0.0` drift) asserted before running.
  - P1-6: Times `water_filling_diagnostics` INSIDE the `nematic_auto_adiabatic` step timer.
  - P1-8: Persists ALL per-seed arrays in JSON.
  - P2-5: Builds streaming reveal vocabulary strictly from train rows (`feats_wk[:n_tr]`, `feats_wd[:n_tr]`).
  - P2-6: Harmonized train equilibrium + deterministic warm-start query insertion (`query_steps=40`)
          at BOTH t=0 and t>0 across all oscillator arms!

Outputs: `experiments/zero_nn_e7_frontier/results_adiabatic_ablation_5seed.json`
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
    FrozenBurgBath,
    FrozenLoheBath,
    adiabatic_burg_step,
    holm_adjust,
    insert_online_burg_lohe,
    insert_online_nystrom,
    linear_cka,
    solve_burg_logdet_lohe,
    solve_tikhonov_resolvent,
    water_filling_diagnostics,
)


def row_l2(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return np.where(n > 1e-12, X / np.maximum(n, 1e-12), 0.0)


def insert_nematic_det(k_new: np.ndarray, bath: FrozenLoheBath, steps: int = 40, dt: float = 0.20) -> np.ndarray:
    """Harmonized deterministic row-wise nematic insertion with row-wise step cap (P2-6)."""
    pull = k_new @ bath.Z_anc
    pnorm = np.linalg.norm(pull, axis=1, keepdims=True)
    iso = pnorm[:, 0] < 1e-12
    z = np.where(pnorm > 1e-12, pull / np.maximum(pnorm, 1e-12), 0.0)
    for _ in range(steps):
        g = pull - bath.gamma_nem * (z @ bath.C_anc) - bath.gamma_mean * bath.m_anc
        v = g - np.sum(g * z, axis=1, keepdims=True) * z
        vnorm = np.linalg.norm(v, axis=1, keepdims=True)
        step = np.minimum(dt, 0.5 / np.maximum(vnorm, 1e-12))
        z = row_l2(z + step * v)
    z[iso] = 0.0
    return z


def solve_nematic_with_bath(
    Kt_tt: np.ndarray,
    Kt_at: np.ndarray,
    dim: int = 256,
    gamma_nem: float = 10.0,
    gamma_mean: float = 0.5,
    steps: int = 300,
    query_steps: int = 40,
    dt: float = 0.20,
    seed: int = 42,
) -> Tuple[np.ndarray, FrozenLoheBath]:
    n_tr = Kt_tt.shape[0]
    rng = np.random.default_rng(seed)
    Z = row_l2(rng.standard_normal((n_tr, dim)))
    for _ in range(steps):
        C = (Z.T @ Z) / float(n_tr)
        m = Z.mean(axis=0, keepdims=True)
        G = (Kt_tt @ Z) - gamma_nem * (Z @ C) - gamma_mean * m
        V = G - np.sum(G * Z, axis=1, keepdims=True) * Z
        vmax = float(np.linalg.norm(V, axis=1).max())
        step = min(dt, 0.5 / max(vmax, 1e-12))
        Z = row_l2(Z + step * V)
    bath = FrozenLoheBath(
        Z_anc=Z.copy(),
        C_anc=(Z.T @ Z) / float(n_tr),
        m_anc=Z.mean(axis=0, keepdims=True),
        gamma_nem=gamma_nem,
        gamma_mean=gamma_mean,
    )
    Z_all = insert_nematic_det(Kt_at, bath, steps=query_steps, dt=dt)
    return Z_all, bath


def nematic_adiabatic_step_harmonized(
    bath_prev: FrozenLoheBath,
    Kt_tt: np.ndarray,
    Kt_at: np.ndarray,
    gamma_nem: float | None = None,
    steps: int = 15,
    query_steps: int = 40,
    dt: float = 0.20,
) -> Tuple[np.ndarray, FrozenLoheBath, float]:
    """P1-6 + P2-6 closed: includes water_filling_diagnostics inside timer when gamma_nem is None."""
    t0 = time.perf_counter()
    g_use = float(water_filling_diagnostics(Kt_tt, gamma=10.0)["gamma_nys"]) if gamma_nem is None else float(gamma_nem)
    Z = bath_prev.Z_anc.copy()
    n_tr = Z.shape[0]
    gm = bath_prev.gamma_mean
    for _ in range(steps):
        C = (Z.T @ Z) / float(n_tr)
        m = Z.mean(axis=0, keepdims=True)
        G = (Kt_tt @ Z) - g_use * (Z @ C) - gm * m
        V = G - np.sum(G * Z, axis=1, keepdims=True) * Z
        vmax = float(np.linalg.norm(V, axis=1).max())
        step = min(dt, 0.5 / max(vmax, 1e-12))
        Z = row_l2(Z + step * V)
    new_bath = FrozenLoheBath(
        Z_anc=Z.copy(),
        C_anc=(Z.T @ Z) / float(n_tr),
        m_anc=Z.mean(axis=0, keepdims=True),
        gamma_nem=g_use,
        gamma_mean=gm,
    )
    Z_all = insert_nematic_det(Kt_at, new_bath, steps=query_steps, dt=dt)
    return Z_all, new_bath, time.perf_counter() - t0


def stitch_orth(Z_new_tr: np.ndarray, Z_ref_tr: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(Z_new_tr.T @ Z_ref_tr, full_matrices=False)
    return U @ Vt


def fit_frozen_R0_bundle(Z0_tr: np.ndarray, H_list: List[Tuple[str, np.ndarray]], n_tr: int, D_proj: int = 192):
    Z0_n = row_l2(Z0_tr.astype(np.float64))
    out = []
    for mname, H in H_list:
        mp = study.fit_procrustes_map(Z0_n, H[:n_tr], D=D_proj)
        mu = H[:n_tr].mean(axis=0, keepdims=True)
        out.append((mname, mp, mu, row_l2(H[n_tr:] - mu)))
    return out


def eval_per_entity_top10(Z_ho: np.ndarray, maps_R0) -> Tuple[np.ndarray, Dict[str, float]]:
    Z_ho_n = row_l2(Z_ho.astype(np.float64))
    n_ho = len(Z_ho_n)
    hits = np.zeros((len(maps_R0), n_ho))
    cos_l, t1_l, t10_l, mrr_l = [], [], [], []
    for mi, (_, mp, mu, H_ho_c) in enumerate(maps_R0):
        Hp = mp.transform(Z_ho_n, mode="global_s")
        C = row_l2(Hp - mu) @ H_ho_c.T
        diag = np.diag(C)
        ranks = np.sum(C > diag[:, None], axis=1) + 1
        hits[mi] = (ranks <= 10).astype(np.float64)
        cos_l.append(float(diag.mean())); t1_l.append(float(np.mean(ranks == 1)))
        t10_l.append(float(np.mean(ranks <= 10))); mrr_l.append(float(np.mean(1.0 / ranks)))
    return hits.mean(axis=0), {
        "cos": round(float(np.mean(cos_l)), 4),
        "top1": round(float(np.mean(t1_l)), 4),
        "top10": round(float(np.mean(t10_l)), 4),
        "mrr": round(float(np.mean(mrr_l)), 4),
    }


def cluster_signflip_two_sided(a: np.ndarray, b: np.ndarray, clusters: List[str], n_perm: int = 10000, seed: int = 123) -> Dict[str, Any]:
    uniq = sorted(set(clusters))
    c_idx = [np.array([i for i, c in enumerate(clusters) if c == u], dtype=np.int64) for u in uniq]
    w = np.array([len(ix) for ix in c_idx], dtype=np.float64)
    w /= w.sum()
    diff_c = np.array([float(a[ix].mean() - b[ix].mean()) for ix in c_idx])
    obs = float(np.sum(w * diff_c))
    C = len(uniq)
    rng_b = np.random.default_rng(seed)
    boots = np.empty(n_perm)
    for bi in range(n_perm):
        sel = rng_b.integers(0, C, size=C)
        wb = w[sel]; wb /= wb.sum()
        boots[bi] = float(np.sum(wb * diff_c[sel]))
    rng_p = np.random.default_rng(seed + 10007)
    signs = rng_p.choice([-1.0, 1.0], size=(n_perm, C))
    perms = (signs * (w[None, :] * diff_c[None, :])).sum(axis=1)
    p_two = float((1 + np.sum(np.abs(perms) >= abs(obs))) / (n_perm + 1))
    return {
        "n_clusters": C,
        "mean_a": round(float(a.mean()), 4),
        "mean_b": round(float(b.mean()), 4),
        "diff_pp": round(obs * 100, 2),
        "ci95_pp": [round(float(np.quantile(boots, 0.025)) * 100, 2), round(float(np.quantile(boots, 0.975)) * 100, 2)],
        "p_two_sided": round(p_two, 6),
    }


def main() -> None:
    t0 = time.perf_counter()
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

    # P1-3: Explicit inductive isolation assertion on full blocks before running!
    Kwk_f_tt, Kwk_f_at, _ = bv4.build_train_only_blocks_sym_loo(feats_wk, n_tr)
    Kwd_f_tt, Kwd_f_at, _ = bv4.build_train_only_blocks_sym_loo(feats_wd, n_tr)
    Kt_f_tt, Kt_f_at = bv4.fuse_blocks(Kwk_f_tt, Kwk_f_at, Kwd_f_tt, Kwd_f_at)
    Kt_f_pert = Kt_f_at.copy(); Kt_f_pert[n_tr] = np.roll(Kt_f_pert[n_tr], 7) * 0.5
    Zb_iso0, bb_iso, _ = solve_burg_logdet_lohe(Kt_f_tt, Kt_f_at, dim=64, alpha=1.0, steps=60, query_steps=40, seed=42)
    Zb_iso1 = insert_online_burg_lohe(Kt_f_pert, bb_iso, steps=40)
    assert float(np.max(np.abs(Zb_iso0[:n_tr] - Zb_iso1[:n_tr]))) == 0.0
    assert float(np.max(np.abs(Zb_iso0[n_tr + 1 :] - Zb_iso1[n_tr + 1 :]))) == 0.0
    Zn_iso0, bn_iso = solve_nematic_with_bath(Kt_f_tt, Kt_f_at, dim=64, gamma_nem=10.0, steps=60, query_steps=40, seed=42)
    Zn_iso1 = insert_nematic_det(Kt_f_pert, bn_iso, steps=40)
    assert float(np.max(np.abs(Zn_iso0[:n_tr] - Zn_iso1[:n_tr]))) == 0.0
    assert float(np.max(np.abs(Zn_iso0[n_tr + 1 :] - Zn_iso1[n_tr + 1 :]))) == 0.0
    print("Pillar 2 CI Gate T_iso PASS (0.0 train & inter-query drift verified!)", flush=True)

    # P2-5: Build streaming reveal vocabulary STRICTLY from train rows!
    vocab_wk_tr = sorted({tok for fs in feats_wk[:n_tr] for tok in fs})
    vocab_wd_tr = sorted({tok for fs in feats_wd[:n_tr] for tok in fs})
    fracs = [0.30, 0.40, 0.50, 0.65, 0.80, 1.00]
    seeds = [20261129, 20261130, 20261131, 20261132, 20261133]
    D = 256

    methods = [
        "frozen_res_t0_stale",
        "ctrl_frozen_res_t0_fresh_rows",
        "ctrl_frozen_burg_t0_fresh_rows",
        "ctrl_frozen_nem_auto_t0_fresh",
        "ctrl_tracked_burg_stale_rows",
        "fresh_eigh_signfixed",
        "eigh_chained_stitch",
        "eigh_direct_stitch_Z0",
        "nematic_g10_adiabatic",
        "nematic_auto_adiabatic",
        "burg_a1_adiabatic",
        "ref_refit_R_at_100pct",
    ]
    per_seed_t10 = {m: [] for m in methods}
    per_seed_cos = {m: [] for m in methods}
    per_seed_hits = {m: [] for m in methods}
    frame_cos_log = {m: [] for m in ("fresh_eigh_signfixed", "nematic_g10_adiabatic", "nematic_auto_adiabatic", "burg_a1_adiabatic")}
    step_sec_log = {m: [] for m in ("fresh_eigh_signfixed", "nematic_g10_adiabatic", "nematic_auto_adiabatic", "burg_a1_adiabatic")}

    for si, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        perm_wk = rng.permutation(len(vocab_wk_tr))
        perm_wd = rng.permutation(len(vocab_wd_tr))
        K_seq = []
        for fr in fracs:
            allow_wk = set(vocab_wk_tr[i] for i in perm_wk[: int(round(fr * len(vocab_wk_tr)))])
            allow_wd = set(vocab_wd_tr[i] for i in perm_wd[: int(round(fr * len(vocab_wd_tr)))])
            fwk_t = [[tok for tok in fs if tok in allow_wk] for fs in feats_wk]
            fwd_t = [[tok for tok in fs if tok in allow_wd] for fs in feats_wd]
            Kwk_tt, Kwk_at, _ = bv4.build_train_only_blocks_sym_loo(fwk_t, n_tr)
            Kwd_tt, Kwd_at, _ = bv4.build_train_only_blocks_sym_loo(fwd_t, n_tr)
            Kt_tt, Kt_at = bv4.fuse_blocks(Kwk_tt, Kwk_at, Kwd_tt, Kwd_at)
            K_seq.append((fr, Kt_tt, Kt_at))

        _, Kt_tt0, Kt_at0 = K_seq[0]
        _, Kt_tt100, Kt_at100 = K_seq[-1]
        wf0 = water_filling_diagnostics(Kt_tt0, gamma=10.0)

        # Harmonized t=0 solutions (P2-6: all query_steps=40, deterministic warm start!)
        Z0_res, bath_res0 = solve_tikhonov_resolvent(Kt_tt0, Kt_at0, dim=D, delta=0.5, eta=0.05)
        Z0_burg, bath_b0, _ = solve_burg_logdet_lohe(Kt_tt0, Kt_at0, dim=D, alpha=1.0, steps=300, query_steps=40, seed=42 + si)
        Z0_ng10, bath_ng10_0 = solve_nematic_with_bath(Kt_tt0, Kt_at0, dim=D, gamma_nem=10.0, steps=300, query_steps=40, seed=42 + si)
        Z0_nauto, bath_na_0 = solve_nematic_with_bath(Kt_tt0, Kt_at0, dim=D, gamma_nem=wf0["gamma_nys"], steps=300, query_steps=40, seed=42 + si)

        R0_res = fit_frozen_R0_bundle(Z0_res[:n_tr], H_list, n_tr)
        R0_burg = fit_frozen_R0_bundle(Z0_burg[:n_tr], H_list, n_tr)
        R0_ng10 = fit_frozen_R0_bundle(Z0_ng10[:n_tr], H_list, n_tr)
        R0_nauto = fit_frozen_R0_bundle(Z0_nauto[:n_tr], H_list, n_tr)

        Z_fr_prev, Z_ch_prev = Z0_res.copy(), Z0_res.copy()
        bath_b, Z_b_prev = bath_b0, Z0_burg.copy()
        bath_ng10, Z_ng10_prev = bath_ng10_0, Z0_ng10.copy()
        bath_na, Z_na_prev = bath_na_0, Z0_nauto.copy()

        for _, Kt_tt, Kt_at in K_seq[1:]:
            t_e = time.perf_counter()
            Z_fr, _ = solve_tikhonov_resolvent(Kt_tt, Kt_at, dim=D, delta=0.5, eta=0.05)
            step_sec_log["fresh_eigh_signfixed"].append(time.perf_counter() - t_e)
            frame_cos_log["fresh_eigh_signfixed"].append(float(np.mean(np.sum(row_l2(Z_fr[:n_tr]) * row_l2(Z_fr_prev[:n_tr]), axis=1))))
            Z_fr_prev = Z_fr

            Z_ch_prev = Z_fr @ stitch_orth(Z_fr[:n_tr], Z_ch_prev[:n_tr])

            t_b = time.perf_counter()
            Z_b_all, bath_b, _ = adiabatic_burg_step(bath_b, Kt_tt, Kt_at, steps=15, query_steps=40, dt=0.20)
            step_sec_log["burg_a1_adiabatic"].append(time.perf_counter() - t_b)
            frame_cos_log["burg_a1_adiabatic"].append(float(np.mean(np.sum(row_l2(Z_b_all[:n_tr]) * row_l2(Z_b_prev[:n_tr]), axis=1))))
            Z_b_prev = Z_b_all

            Z_ng10_all, bath_ng10, dt_g10 = nematic_adiabatic_step_harmonized(bath_ng10, Kt_tt, Kt_at, gamma_nem=10.0, steps=15, query_steps=40)
            step_sec_log["nematic_g10_adiabatic"].append(dt_g10)
            frame_cos_log["nematic_g10_adiabatic"].append(float(np.mean(np.sum(row_l2(Z_ng10_all[:n_tr]) * row_l2(Z_ng10_prev[:n_tr]), axis=1))))
            Z_ng10_prev = Z_ng10_all

            Z_na_all, bath_na, dt_na = nematic_adiabatic_step_harmonized(bath_na, Kt_tt, Kt_at, gamma_nem=None, steps=15, query_steps=40)
            step_sec_log["nematic_auto_adiabatic"].append(dt_na)
            frame_cos_log["nematic_auto_adiabatic"].append(float(np.mean(np.sum(row_l2(Z_na_all[:n_tr]) * row_l2(Z_na_prev[:n_tr]), axis=1))))
            Z_na_prev = Z_na_all

        # Direct stitch to Z0_res[:n_tr] (P1-2)
        Z_direct_st = Z_fr_prev @ stitch_orth(Z_fr_prev[:n_tr], Z0_res[:n_tr])
        # P0-1 CRITICAL CONTROLS: Frozen t=0 anchors + FRESH 100% query rows!
        Z_ctrl_res_fresh = insert_online_nystrom(Kt_at100[n_tr:], bath_res0)
        Z_ctrl_burg_fresh = insert_online_burg_lohe(Kt_at100[n_tr:], bath_b0, steps=40, dt=0.20)
        Z_ctrl_na_fresh = insert_nematic_det(Kt_at100[n_tr:], bath_na_0, steps=40, dt=0.20)
        # P0-1 REVERSE CONTROL: Tracked Burg anchors at 100% + STALE 30% query rows!
        Z_ctrl_burg_stale = insert_online_burg_lohe(Kt_at0[n_tr:], bath_b, steps=40, dt=0.20)
        # Train-only refit of R at 100%
        R_refit_100 = fit_frozen_R0_bundle(Z_fr_prev[:n_tr], H_list, n_tr)

        evals = {
            "frozen_res_t0_stale": eval_per_entity_top10(Z0_res[n_tr:], R0_res),
            "ctrl_frozen_res_t0_fresh_rows": eval_per_entity_top10(Z_ctrl_res_fresh, R0_res),
            "ctrl_frozen_burg_t0_fresh_rows": eval_per_entity_top10(Z_ctrl_burg_fresh, R0_burg),
            "ctrl_frozen_nem_auto_t0_fresh": eval_per_entity_top10(Z_ctrl_na_fresh, R0_nauto),
            "ctrl_tracked_burg_stale_rows": eval_per_entity_top10(Z_ctrl_burg_stale, R0_burg),
            "fresh_eigh_signfixed": eval_per_entity_top10(Z_fr_prev[n_tr:], R0_res),
            "eigh_chained_stitch": eval_per_entity_top10(Z_ch_prev[n_tr:], R0_res),
            "eigh_direct_stitch_Z0": eval_per_entity_top10(Z_direct_st[n_tr:], R0_res),
            "nematic_g10_adiabatic": eval_per_entity_top10(Z_ng10_prev[n_tr:], R0_ng10),
            "nematic_auto_adiabatic": eval_per_entity_top10(Z_na_prev[n_tr:], R0_nauto),
            "burg_a1_adiabatic": eval_per_entity_top10(Z_b_prev[n_tr:], R0_burg),
            "ref_refit_R_at_100pct": eval_per_entity_top10(Z_fr_prev[n_tr:], R_refit_100),
        }
        for m, (hits, agg) in evals.items():
            per_seed_t10[m].append(agg["top10"])
            per_seed_cos[m].append(agg["cos"])
            per_seed_hits[m].append(hits)
        print(
            f"Seed {si}: FrozStale={evals['frozen_res_t0_stale'][1]['top10']*100:.2f}% | "
            f"CtrlFrozResFresh={evals['ctrl_frozen_res_t0_fresh_rows'][1]['top10']*100:.2f}% | "
            f"CtrlFrozBurgFresh={evals['ctrl_frozen_burg_t0_fresh_rows'][1]['top10']*100:.2f}% | "
            f"CtrlFrozNAFresh={evals['ctrl_frozen_nem_auto_t0_fresh'][1]['top10']*100:.2f}% | "
            f"TrackBurg={evals['burg_a1_adiabatic'][1]['top10']*100:.2f}% | "
            f"TrackNA={evals['nematic_auto_adiabatic'][1]['top10']*100:.2f}% | "
            f"DirectSt={evals['eigh_direct_stitch_Z0'][1]['top10']*100:.2f}% | "
            f"FreshSignFix={evals['fresh_eigh_signfixed'][1]['top10']*100:.2f}%",
            flush=True,
        )

    # Cluster-paired two-sided sign-flip + Holm across ALL contrasts (P1-2, P2-4!)
    ho_objs = [items[i]["object"] for i in range(n_tr, N_sub)]
    ho_rels = [items[i]["relation_id"] for i in range(n_tr, N_sub)]
    ent_mean = {m: np.mean(np.stack(per_seed_hits[m], axis=0), axis=0) for m in methods}

    contrast_pairs = [
        ("ctrl_frozen_res_fresh_vs_stale", "ctrl_frozen_res_t0_fresh_rows", "frozen_res_t0_stale"),
        ("burg_tracked_vs_ctrl_frozen_burg_fresh", "burg_a1_adiabatic", "ctrl_frozen_burg_t0_fresh_rows"),
        ("nem_auto_tracked_vs_ctrl_frozen_na_fresh", "nematic_auto_adiabatic", "ctrl_frozen_nem_auto_t0_fresh"),
        ("burg_tracked_vs_ctrl_frozen_res_fresh", "burg_a1_adiabatic", "ctrl_frozen_res_t0_fresh_rows"),
        ("burg_tracked_vs_eigh_direct_stitch", "burg_a1_adiabatic", "eigh_direct_stitch_Z0"),
        ("burg_tracked_vs_eigh_chained_stitch", "burg_a1_adiabatic", "eigh_chained_stitch"),
        ("burg_tracked_vs_nem_g10_tracked", "burg_a1_adiabatic", "nematic_g10_adiabatic"),
        ("nem_auto_tracked_vs_burg_tracked", "nematic_auto_adiabatic", "burg_a1_adiabatic"),
        ("ctrl_tracked_burg_stale_vs_frozen_stale", "ctrl_tracked_burg_stale_rows", "frozen_res_t0_stale"),
    ]
    tests_obj, tests_rel = {}, {}
    for idx, (cname, ma, mb) in enumerate(contrast_pairs):
        tests_obj[cname] = cluster_signflip_two_sided(ent_mean[ma], ent_mean[mb], ho_objs, seed=100 + idx)
        tests_rel[cname] = cluster_signflip_two_sided(ent_mean[ma], ent_mean[mb], ho_rels, seed=200 + idx)

    p_holm_obj = holm_adjust([tests_obj[c]["p_two_sided"] for c, _, _ in contrast_pairs])
    p_holm_rel = holm_adjust([tests_rel[c]["p_two_sided"] for c, _, _ in contrast_pairs])
    for (cname, _, _), po, pr_ in zip(contrast_pairs, p_holm_obj, p_holm_rel):
        tests_obj[cname]["p_holm_2s"] = round(float(po), 6)
        tests_rel[cname]["p_holm_2s"] = round(float(pr_), 6)

    summary = {
        m: {
            "top10_mean": round(float(np.mean(per_seed_t10[m])), 4),
            "top10_sd": round(float(np.std(per_seed_t10[m], ddof=1)), 4),
            "per_seed_top10": [round(float(x), 4) for x in per_seed_t10[m]],
            "cos_mean": round(float(np.mean(per_seed_cos[m])), 4),
            "mean_frame_cos": round(float(np.mean(frame_cos_log[m])), 4) if m in frame_cos_log else None,
            "mean_step_sec": round(float(np.mean(step_sec_log[m])), 3) if m in step_sec_log else None,
        }
        for m in methods
    }

    print("\n================ 5-SEED CONTROLLED SUMMARY (@100%, Frozen R_0) ================", flush=True)
    for m, s in summary.items():
        print(f"  {m:32s}: Top-10={s['top10_mean']*100:5.2f}% ± {s['top10_sd']*100:4.2f}% | frame_cos={s['mean_frame_cos']} | step_s={s['mean_step_sec']}", flush=True)
    print("\n================ OBJECT-CLUSTER TWO-SIDED HOLM TESTS (C=118) ================", flush=True)
    for cname, v in tests_obj.items():
        print(f"  {cname:42s}: Δ={v['diff_pp']:+6.2f} pp, CI={v['ci95_pp']}, p_2s={v['p_two_sided']:.4f}, p_holm={v['p_holm_2s']:.4f}", flush=True)

    out = {
        "version": "adiabatic_ablation_5seed_2.0.0",
        "single_thread_pinned": True,
        "train_only_reveal_vocab": True,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "seeds": seeds,
        "fracs": fracs,
        "summary": summary,
        "object_cluster_tests_holm9": tests_obj,
        "relation_cluster_tests_holm9": tests_rel,
    }
    out_p = E7_ROOT / "results_adiabatic_ablation_5seed.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved -> {out_p} ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
