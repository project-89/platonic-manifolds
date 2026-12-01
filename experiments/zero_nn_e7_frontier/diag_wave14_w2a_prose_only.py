#!/usr/bin/env python3
"""
Wave 14 Post-Hoc Diagnostic (R2-P2-6): W2-a Prose-Only vs Heading-Only `blk[0]` AUROC.

Using the exact locked `val_calibration_wave14_50k_lm_r2.json` normalization statistics
(`val_pgeo_norm_stats_0995`) and `bench_wave14_w1_w2_50k_lm_r2.rollout_articles_wave14_aligned`,
this fast (~10s CPU) diagnostic evaluates W2-a `blk[0]` AUROC separately on:
  1. All `blk[0]` boundaries (matching locked R2 `val` / `test` verbatim)
  2. Prose-only `blk[0]` boundaries (excluding WikiText `" ="` token_id=796 section headings)
  3. Heading-only `blk[0]` boundaries (`token_id == 796` only)

Zero neural networks, zero backpropagation, read-only against locked R2 calibration.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
WAYFARING_ROOT = ROOT.parents[3]
_PLATONIC_CANDIDATES = [
    ROOT.parents[4] / "coherence-lattice" / "platonic-manifolds",
    ROOT.parents[3] / "coherence-lattice" / "platonic-manifolds",
]
PLATONIC_ROOT = next(p for p in _PLATONIC_CANDIDATES if (p / "zero_nn").exists())
if str(PLATONIC_ROOT) not in sys.path:
    sys.path.insert(0, str(PLATONIC_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench_wave14_w1_w2_50k_lm_r2 import (
    CACHE_DIR,
    CAL_OUT_JSON,
    EOS_ID,
    GPT2_SNAP,
    TOK_PATH,
    V,
    build_centered_semantic_atlas,
    git_rev_parse,
    group_articles_with_meta,
    paired_wilcoxon_report,
    partition_articles_into_20_chunks,
    roc_auc_binary,
    rollout_articles_wave14_aligned,
    sha256_file,
    truncate_atlas_subspace,
)

HEADING_EQ_ID = 796  # GPT-2 token " ="
OUT_JSON = ROOT / "results_wave14_w2a_prose_only_diag.json"


def score_subset(ev, def_m, def_s, sm_m, sm_s, surp_tbl, mask_keep):
    y = ev["w2a_is_blk0"][mask_keep]
    d = ev["w2a_deflection_norm"][mask_keep]
    s = ev["w2a_sm_innovation"][mask_keep]
    pgeo = (d - def_m) / def_s + (s - sm_m) / sm_s
    surp = surp_tbl[ev["w2a_tok_ids"][mask_keep]]
    return {
        "n_pos": int(np.sum(y)),
        "n_total": int(len(y)),
        "auroc_pgeo": roc_auc_binary(y, pgeo),
        "auroc_def_only": roc_auc_binary(y, d),
        "auroc_sm_only": roc_auc_binary(y, s),
        "auroc_unigram_surp": roc_auc_binary(y, surp),
    }


def main() -> None:
    cal = json.loads(CAL_OUT_JSON.read_text())
    st = cal["pillar_w2_val_cal"]["val_pgeo_norm_stats_0995"]
    def_m, def_s, sm_m, sm_s = float(st["def_mean"]), float(st["def_std"]), float(st["sm_mean"]), float(st["sm_std"])

    tok = AutoTokenizer.from_pretrained(str(GPT2_SNAP), local_files_only=True)
    tok_bundle = torch.load(TOK_PATH, map_location="cpu", weights_only=False)
    tr_toks = tok_bundle["train"].numpy().astype(np.int32)
    val_toks_raw = tok_bundle["val"].numpy().astype(np.int32)
    te_toks_raw = tok_bundle["test"].numpy().astype(np.int32)
    del tok_bundle

    train_uni = np.bincount(tr_toks, minlength=V).astype(np.int64)
    uni_no_eos = train_uni.copy()
    uni_no_eos[EOS_ID] = 0
    log_uni = np.log((uni_no_eos.astype(np.float64) + 1.0) / float(uni_no_eos.sum() + V)).astype(np.float32)
    surp_tbl = -log_uni.astype(np.float64)

    atlas = np.load(CACHE_DIR / "cc_dirjw_p05_80st_s911.npz")
    U_out = atlas["U_out"].astype(np.float32)
    W_in = atlas["W_in"].astype(np.float32)
    W_unit = W_in / np.maximum(np.linalg.norm(W_in, axis=1, keepdims=True), 1e-12)
    active_mask = np.linalg.norm(U_out, axis=1) > 1e-12
    U_cent, _, _ = build_centered_semantic_atlas(U_out, train_uni, eos_id=EOS_ID, sif_a=float("inf"), center=True)
    V_sm_32 = truncate_atlas_subspace(U_cent[active_mask], U_cent, W_unit, rank=32)["V_r"]

    val_articles = group_articles_with_meta(val_toks_raw, tok)
    test_articles = group_articles_with_meta(te_toks_raw, tok)
    test_chunks = partition_articles_into_20_chunks(test_articles, n_chunks=20)

    val_ev = rollout_articles_wave14_aligned(val_articles, U_cent, decay_lambda=0.995, V_sm=V_sm_32, eps_sm=1.0)
    val_all_m = np.ones(len(val_ev["w2a_is_blk0"]), dtype=np.bool_)
    val_prose_m = ~(val_ev["w2a_is_blk0"] & (val_ev["w2a_tok_ids"] == HEADING_EQ_ID))
    val_head_m = ~(val_ev["w2a_is_blk0"] & (val_ev["w2a_tok_ids"] != HEADING_EQ_ID))

    val_res = {
        "all_blk0": score_subset(val_ev, def_m, def_s, sm_m, sm_s, surp_tbl, val_all_m),
        "prose_only_excl_eq_heading": score_subset(val_ev, def_m, def_s, sm_m, sm_s, surp_tbl, val_prose_m),
        "heading_eq_only": score_subset(val_ev, def_m, def_s, sm_m, sm_s, surp_tbl, val_head_m),
    }

    per_chunk = {k: {"pgeo": [], "def": [], "sm": [], "surp": [], "n_pos": 0, "n_tot": 0} for k in ["all_blk0", "prose_only_excl_eq_heading", "heading_eq_only"]}
    for ch in test_chunks:
        ce = rollout_articles_wave14_aligned(ch, U_cent, decay_lambda=0.995, V_sm=V_sm_32, eps_sm=1.0)
        masks = {
            "all_blk0": np.ones(len(ce["w2a_is_blk0"]), dtype=np.bool_),
            "prose_only_excl_eq_heading": ~(ce["w2a_is_blk0"] & (ce["w2a_tok_ids"] == HEADING_EQ_ID)),
            "heading_eq_only": ~(ce["w2a_is_blk0"] & (ce["w2a_tok_ids"] != HEADING_EQ_ID)),
        }
        for k, mk in masks.items():
            sc = score_subset(ce, def_m, def_s, sm_m, sm_s, surp_tbl, mk)
            per_chunk[k]["pgeo"].append(sc["auroc_pgeo"])
            per_chunk[k]["def"].append(sc["auroc_def_only"])
            per_chunk[k]["sm"].append(sc["auroc_sm_only"])
            per_chunk[k]["surp"].append(sc["auroc_unigram_surp"])
            per_chunk[k]["n_pos"] += sc["n_pos"]
            per_chunk[k]["n_tot"] += sc["n_total"]

    test_res = {}
    for k, d in per_chunk.items():
        test_res[k] = {
            "n_pos": d["n_pos"],
            "n_total": d["n_tot"],
            "mean_auroc_pgeo": float(np.mean(d["pgeo"])),
            "mean_auroc_def_only": float(np.mean(d["def"])),
            "mean_auroc_sm_only": float(np.mean(d["sm"])),
            "mean_auroc_unigram_surp": float(np.mean(d["surp"])),
            "vs_chance_050": paired_wilcoxon_report(np.array(d["pgeo"]), np.full(20, 0.5), higher_is_better=True),
            "vs_unigram_surp": paired_wilcoxon_report(np.array(d["pgeo"]), np.array(d["surp"]), higher_is_better=True),
        }

    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": {
            "code_git_commit_wayfaring": git_rev_parse(WAYFARING_ROOT, "HEAD"),
            "code_git_commit_platonic": git_rev_parse(PLATONIC_ROOT, "HEAD"),
            "val_calibration_sha256": sha256_file(CAL_OUT_JSON),
            "script_sha256": sha256_file(Path(__file__)),
        },
        "heading_token_excluded": {"token": " =", "token_id": HEADING_EQ_ID},
        "val": val_res,
        "test_20chunk_mean": test_res,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(json.dumps({"val": val_res, "test": {k: {kk: vv for kk, vv in v.items() if kk not in ("vs_chance_050", "vs_unigram_surp")} for k, v in test_res.items()}}, indent=2))
    print("Prose-only test vs 0.50:", test_res["prose_only_excl_eq_heading"]["vs_chance_050"])
    print("Prose-only test vs surp:", test_res["prose_only_excl_eq_heading"]["vs_unigram_surp"])


if __name__ == "__main__":
    main()
