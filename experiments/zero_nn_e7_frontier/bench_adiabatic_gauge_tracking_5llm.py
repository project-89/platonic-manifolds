#!/usr/bin/env python3
"""
Overnight Pillar 2 (v2 — Fable 5.2 P0-1 / P1-3 / P1-7 / P2-5 / P2-9 / P2-14 Closed)
Regime A (Streaming Knowledge 30%->100%) & Regime B (Cross-View Homotopy K_wk -> K_wd)
With Frozen-Anchor + Fresh-Rows Controls Behind Frozen R_0 Across ALL 5 Real 7B–9B LLMs
========================================================================================
Single-thread pinned BLAS driver. Adds the decisive P0-1 controls (`ctrl_frozen_res_fresh`,
`ctrl_frozen_burg_fresh`, `eigh_direct_stitch_Z0`) alongside `frozen_res_t0_stale`,
`fresh_eigh_signfixed`, `eigh_chained_stitch`, and `burg_lohe_adiabatic` on BOTH Regime A
and Regime B, with explicit inductive isolation assertion and train-only reveal vocabulary.

Outputs: `experiments/zero_nn_e7_frontier/results_adiabatic_gauge_tracking_5llm.json`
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
    adiabatic_burg_step,
    insert_online_burg_lohe,
    insert_online_nystrom,
    linear_cka,
    participation_ratio,
    solve_burg_logdet_lohe,
    solve_tikhonov_resolvent,
)


def row_l2(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return np.where(n > 1e-12, X / np.maximum(n, 1e-12), 0.0)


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


def eval_frozen_R0_5llms(Z_ho: np.ndarray, maps_R0) -> Dict[str, float]:
    Z_ho_n = row_l2(Z_ho.astype(np.float64))
    cos_l, t1_l, t10_l, mrr_l = [], [], [], []
    for _, mp, mu, H_ho_c in maps_R0:
        Hp = mp.transform(Z_ho_n, mode="global_s")
        C = row_l2(Hp - mu) @ H_ho_c.T
        diag = np.diag(C)
        ranks = np.sum(C > diag[:, None], axis=1) + 1
        cos_l.append(float(diag.mean())); t1_l.append(float(np.mean(ranks == 1)))
        t10_l.append(float(np.mean(ranks <= 10))); mrr_l.append(float(np.mean(1.0 / ranks)))
    return {
        "cos": round(float(np.mean(cos_l)), 4),
        "top1": round(float(np.mean(t1_l)), 4),
        "top10": round(float(np.mean(t10_l)), 4),
        "mrr": round(float(np.mean(mrr_l)), 4),
    }


def run_regime(
    name: str,
    K_seq: List[Tuple[str, np.ndarray, np.ndarray]],
    H_list: List[Tuple[str, np.ndarray]],
    n_tr: int,
    D: int = 256,
    alpha_burg: float = 1.0,
    delta_res: float = 0.5,
) -> Dict[str, Any]:
    print(f"\n==================== {name} ====================", flush=True)
    _, Kt_tt0, Kt_at0 = K_seq[0]

    Z0_res_all, bath_res0 = solve_tikhonov_resolvent(Kt_tt0, Kt_at0, dim=D, delta=delta_res, eta=0.05)
    Z0_burg_all, bath_b0, _ = solve_burg_logdet_lohe(Kt_tt0, Kt_at0, dim=D, alpha=alpha_burg, steps=300, query_steps=40, seed=42)

    R0_res = fit_frozen_R0_bundle(Z0_res_all[:n_tr], H_list, n_tr)
    R0_burg = fit_frozen_R0_bundle(Z0_burg_all[:n_tr], H_list, n_tr)

    bath_b = bath_b0
    Z_burg_prev = Z0_burg_all.copy()
    Z_fresh_prev = Z0_res_all.copy()
    Z_ch_prev = Z0_res_all.copy()

    history: List[Dict[str, Any]] = []
    hdr = (
        f"{'Step':10s} | {'FrozStale':>9s} | {'CtrlResFr':>9s} | {'CtrlBrgFr':>9s} | "
        f"{'FreshSign':>9s} | {'ChStitch':>8s} | {'DirStZ0':>8s} | {'BurgODE':>8s} | {'BrgCos':>6s} | {'BrgCKA':>6s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    for idx, (label, Kt_tt, Kt_at) in enumerate(K_seq):
        m_stale = eval_frozen_R0_5llms(Z0_res_all[n_tr:], R0_res)
        # P0-1 decisive controls: frozen t=0 anchors + fresh t query rows!
        Z_ctrl_res = insert_online_nystrom(Kt_at[n_tr:], bath_res0)
        Z_ctrl_brg = insert_online_burg_lohe(Kt_at[n_tr:], bath_b0, steps=40, dt=0.20)
        m_ctrl_res = eval_frozen_R0_5llms(Z_ctrl_res, R0_res)
        m_ctrl_brg = eval_frozen_R0_5llms(Z_ctrl_brg, R0_burg)

        t0 = time.perf_counter()
        Z_fresh, _ = solve_tikhonov_resolvent(Kt_tt, Kt_at, dim=D, delta=delta_res, eta=0.05)
        dt_eig = time.perf_counter() - t0
        m_fresh = eval_frozen_R0_5llms(Z_fresh[n_tr:], R0_res)
        fresh_frame_cos = float(np.mean(np.sum(row_l2(Z_fresh[:n_tr]) * row_l2(Z_fresh_prev[:n_tr]), axis=1)))

        Z_ch = Z_fresh @ stitch_orth(Z_fresh[:n_tr], Z_ch_prev[:n_tr])
        m_ch = eval_frozen_R0_5llms(Z_ch[n_tr:], R0_res)
        Z_dir = Z_fresh @ stitch_orth(Z_fresh[:n_tr], Z0_res_all[:n_tr])
        m_dir = eval_frozen_R0_5llms(Z_dir[n_tr:], R0_res)

        if idx == 0:
            Z_burg_all, dt_ode = Z0_burg_all.copy(), 0.0
        else:
            t_b = time.perf_counter()
            Z_burg_all, bath_b, _ = adiabatic_burg_step(bath_b, Kt_tt, Kt_at, steps=15, query_steps=40, dt=0.20)
            dt_ode = time.perf_counter() - t_b
        m_burg = eval_frozen_R0_5llms(Z_burg_all[n_tr:], R0_burg)
        burg_frame_cos = float(np.mean(np.sum(row_l2(Z_burg_all[:n_tr]) * row_l2(Z_burg_prev[:n_tr]), axis=1)))
        burg_cka = float(linear_cka(Z_burg_all[:n_tr], Z_fresh[:n_tr]))

        rec = {
            "step": idx,
            "label": label,
            "frozen_res_t0_stale": m_stale,
            "ctrl_frozen_res_t0_fresh_rows": m_ctrl_res,
            "ctrl_frozen_burg_t0_fresh_rows": m_ctrl_brg,
            "fresh_eigh_signfixed": {**m_fresh, "frame_cos": round(fresh_frame_cos, 4), "sec": round(dt_eig, 3)},
            "eigh_chained_stitch": m_ch,
            "eigh_direct_stitch_Z0": m_dir,
            "burg_lohe_adiabatic": {
                **m_burg,
                "frame_cos": round(burg_frame_cos, 4),
                "cka_vs_fresh_resolvent": round(burg_cka, 4),
                "PR_train": round(participation_ratio(bath_b.Z_anc), 2),
                "sec": round(dt_ode, 3),
            },
        }
        history.append(rec)
        print(
            f"{label:10s} | {m_stale['top10']*100:8.2f}% | {m_ctrl_res['top10']*100:8.2f}% | {m_ctrl_brg['top10']*100:8.2f}% | "
            f"{m_fresh['top10']*100:8.2f}% | {m_ch['top10']*100:7.2f}% | {m_dir['top10']*100:7.2f}% | {m_burg['top10']*100:7.2f}% | "
            f"{burg_frame_cos:6.4f} | {burg_cka:6.4f}",
            flush=True,
        )
        Z_fresh_prev = Z_fresh
        Z_ch_prev = Z_ch
        Z_burg_prev = Z_burg_all

    after = history[1:]
    return {
        "name": name,
        "summary_mean_after_t0": {
            "frozen_res_stale_top10": round(float(np.mean([h["frozen_res_t0_stale"]["top10"] for h in after])), 4),
            "ctrl_frozen_res_fresh_top10": round(float(np.mean([h["ctrl_frozen_res_t0_fresh_rows"]["top10"] for h in after])), 4),
            "ctrl_frozen_burg_fresh_top10": round(float(np.mean([h["ctrl_frozen_burg_t0_fresh_rows"]["top10"] for h in after])), 4),
            "fresh_eigh_signfixed_top10": round(float(np.mean([h["fresh_eigh_signfixed"]["top10"] for h in after])), 4),
            "eigh_chained_stitch_top10": round(float(np.mean([h["eigh_chained_stitch"]["top10"] for h in after])), 4),
            "eigh_direct_stitch_Z0_top10": round(float(np.mean([h["eigh_direct_stitch_Z0"]["top10"] for h in after])), 4),
            "burg_adiabatic_top10": round(float(np.mean([h["burg_lohe_adiabatic"]["top10"] for h in after])), 4),
            "fresh_eigh_mean_frame_cos": round(float(np.mean([h["fresh_eigh_signfixed"]["frame_cos"] for h in after])), 4),
            "burg_mean_frame_cos": round(float(np.mean([h["burg_lohe_adiabatic"]["frame_cos"] for h in after])), 4),
            "burg_mean_cka_vs_fresh": round(float(np.mean([h["burg_lohe_adiabatic"]["cka_vs_fresh_resolvent"] for h in after])), 4),
            "mean_eigh_sec": round(float(np.mean([h["fresh_eigh_signfixed"]["sec"] for h in after])), 3),
            "mean_burg_ode_sec": round(float(np.mean([h["burg_lohe_adiabatic"]["sec"] for h in after])), 3),
        },
        "history": history,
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

    # P1-3: Explicit inductive isolation gate check!
    Kwk_tt, Kwk_at, _ = bv4.build_train_only_blocks_sym_loo(feats_wk, n_tr)
    Kwd_tt, Kwd_at, _ = bv4.build_train_only_blocks_sym_loo(feats_wd, n_tr)
    Kt_tt_full, Kt_at_full = bv4.fuse_blocks(Kwk_tt, Kwk_at, Kwd_tt, Kwd_at)
    Kt_pert = Kt_at_full.copy(); Kt_pert[n_tr] = np.roll(Kt_pert[n_tr], 7) * 0.5
    Zr0, br0 = solve_tikhonov_resolvent(Kt_tt_full, Kt_at_full, dim=64, delta=0.5, eta=0.05)
    Zr1 = insert_online_nystrom(Kt_pert, br0)
    assert float(np.max(np.abs(Zr0[:n_tr] - Zr1[:n_tr]))) == 0.0
    assert float(np.max(np.abs(Zr0[n_tr + 1 :] - Zr1[n_tr + 1 :]))) == 0.0
    Zb0, bb0, _ = solve_burg_logdet_lohe(Kt_tt_full, Kt_at_full, dim=64, alpha=1.0, steps=60, query_steps=40, seed=42)
    Zb1 = insert_online_burg_lohe(Kt_pert, bb0, steps=40)
    assert float(np.max(np.abs(Zb0[:n_tr] - Zb1[:n_tr]))) == 0.0
    assert float(np.max(np.abs(Zb0[n_tr + 1 :] - Zb1[n_tr + 1 :]))) == 0.0

    # P2-5: Build reveal vocabulary strictly from train rows!
    rng = np.random.default_rng(20261129)
    vocab_wk_tr = sorted({tok for fs in feats_wk[:n_tr] for tok in fs})
    vocab_wd_tr = sorted({tok for fs in feats_wd[:n_tr] for tok in fs})
    perm_wk = rng.permutation(len(vocab_wk_tr))
    perm_wd = rng.permutation(len(vocab_wd_tr))

    fracs = [0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    K_seq_A = []
    for fr in fracs:
        allow_wk = set(vocab_wk_tr[i] for i in perm_wk[: int(round(fr * len(vocab_wk_tr)))])
        allow_wd = set(vocab_wd_tr[i] for i in perm_wd[: int(round(fr * len(vocab_wd_tr)))])
        fwk_t = [[tok for tok in fs if tok in allow_wk] for fs in feats_wk]
        fwd_t = [[tok for tok in fs if tok in allow_wd] for fs in feats_wd]
        Kwk_t, Kwk_a, _ = bv4.build_train_only_blocks_sym_loo(fwk_t, n_tr)
        Kwd_t, Kwd_a, _ = bv4.build_train_only_blocks_sym_loo(fwd_t, n_tr)
        Kt_t, Kt_a = bv4.fuse_blocks(Kwk_t, Kwk_a, Kwd_t, Kwd_a)
        K_seq_A.append((f"frac={int(fr*100)}%", Kt_t, Kt_a))

    res_A = run_regime("Regime A: Streaming Knowledge (30% -> 100%, Frozen R_0 + Controls)", K_seq_A, H_list, n_tr)

    K_seq_B = []
    for s_val in np.linspace(0.10, 0.90, 9):
        Kt_tt_raw = (1.0 - s_val) * Kwk_tt + s_val * Kwd_tt
        d_tt = Kt_tt_raw.sum(axis=1)
        isq_tt = np.where(d_tt > 1e-12, 1.0 / np.sqrt(np.maximum(d_tt, 1e-12)), 0.0)
        Kt_tt = 0.5 * ((Kt_tt_raw * isq_tt[:, None]) * isq_tt[None, :] + ((Kt_tt_raw * isq_tt[:, None]) * isq_tt[None, :]).T)
        Kt_at_raw = (1.0 - s_val) * Kwk_at + s_val * Kwd_at
        d_at = Kt_at_raw.sum(axis=1)
        isq_at = np.where(d_at > 1e-12, 1.0 / np.sqrt(np.maximum(d_at, 1e-12)), 0.0)
        Kt_at = (Kt_at_raw * isq_at[:, None]) * isq_tt[None, :]
        K_seq_B.append((f"s={s_val:.2f}", Kt_tt, Kt_at))

    res_B = run_regime("Regime B: Cross-View Homotopy K_wk -> K_wd (Frozen R_0 + Controls)", K_seq_B, H_list, n_tr)

    out = {
        "version": "adiabatic_gauge_tracking_5llm_2.0.0",
        "single_thread_pinned": True,
        "train_only_reveal_vocab": True,
        "total_elapsed_s": round(time.perf_counter() - t_all, 1),
        "regime_A_streaming_knowledge": res_A,
        "regime_B_view_homotopy": res_B,
    }
    out_p = E7_ROOT / "results_adiabatic_gauge_tracking_5llm.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved -> {out_p} ({out['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
