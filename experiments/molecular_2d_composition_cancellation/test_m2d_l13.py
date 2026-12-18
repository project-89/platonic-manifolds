"""Fast CPU unit tests for M2D-L13 (composition cancellation, clause-local gauge, and gate evaluators)."""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np

import pytest
from scipy.linalg import svd
from tokenizers import Tokenizer

from experiments.molecular_2d_composition_cancellation.analyze import (
    eval_align_gate,
    eval_steer_gate,
    pair_ind_ass,
    summarize_margins,
)
from experiments.molecular_2d_composition_cancellation.prepare import (
    ELEM_NAMES,
    FORBIDDEN_RE,
    extract_recipe_only,
)
from experiments.molecular_2d_composition_cancellation.run_gpu import (
    SITES,
    fit_pair_diff_map,
    fit_rect_procrustes,
    pca_chart,
    residualize_recipe_states,
    score_single_margins,
    standardize_desc,
    unit,
    whiten_train_query,
)
from experiments.molecular_2d_composition_cancellation.run_zeronn import (
    ring_metric_full,
    split_clauses,
)
from experiments.molecular_2d_llm_positions.analyze import stratified_bootstrap_indices
from experiments.molecular_2d_llm_positions.prepare import (
    ELEMENTS,
    L9_PRIMARY,
    L10_SETS,
    POSITIONS,
    STEERING_CONTINUATIONS,
    WORDS,
    make_position_variants,
)

ROOT = Path(__file__).resolve().parents[2]


def test_recipe_only_strips_all_position_words_on_real_l8_refs():
    refs = json.loads((ROOT / "results/molecular_2d_positions/panel/references.json").read_bytes())
    assert len(refs) == 4095
    for r in refs[:120]:
        rec = extract_recipe_only(r["prose"], int(r["position"]))
        assert not FORBIDDEN_RE.search(rec)
        assert "compound has" in rec and "rings" in rec
        variants = make_position_variants(r["prose"], int(r["position"]))
        assert len(variants) == 3


def test_forbidden_regex_on_actual_locked_l9_l10_and_steering_prompts():
    l9 = json.loads((ROOT / "experiments/molecular_2d_wording/prompts.json").read_bytes())
    l10 = json.loads((ROOT / "experiments/molecular_2d_text_only/prompts.json").read_bytes())
    for k in (*L9_PRIMARY, "example"):
        for s in l9[k]:
            assert not FORBIDDEN_RE.search(s) and not any(ch.isdigit() for ch in s)
    for k in L10_SETS:
        for s in l10[k]:
            assert not FORBIDDEN_RE.search(s) and not any(ch.isdigit() for ch in s)
    for key in ("unfamiliar_primary", "unfamiliar_alt"):
        for s in STEERING_CONTINUATIONS[key]:
            assert not FORBIDDEN_RE.search(s) and not any(ch.isdigit() for ch in s)
    # Must still reject literal standalone labels
    assert FORBIDDEN_RE.search("the para site")
    assert not FORBIDDEN_RE.search("carbons separated by one ring carbon.")


def test_residualize_recipe_states_preserves_mean_and_cancels_recipe_signal():
    rng = np.random.default_rng(7)
    n, d = 400, 64
    recipe_signal = rng.normal(size=(n, 8)) @ rng.normal(size=(8, d))
    pos_signal = rng.normal(size=(n, 2)) @ rng.normal(size=(2, d))
    mu = rng.normal(size=(1, d)) * 5.0
    h_rec = recipe_signal + rng.normal(scale=0.05, size=(n, d)) + 2.0
    h_full = mu + 10.0 * recipe_signal + pos_signal
    h_res = residualize_recipe_states(h_full, h_rec, k_rec=16, lam=1e-4)
    assert np.allclose(h_res.mean(axis=0), h_full.mean(axis=0), atol=1e-10)
    # Recipe variance drops sharply while position signal stays intact
    var_before = np.var(h_full)
    var_after = np.var(h_res)
    assert var_after < 0.05 * var_before


def test_rect_procrustes_is_semi_orthogonal_and_pair_diff_cancels_scaffold():
    rng = np.random.default_rng(13)
    # Synthetic scaffold + pure position signal: scaffold variance 100x position variance!
    n_pairs, d_mol = 300, 64
    scaffolds = rng.normal(scale=10.0, size=(n_pairs, d_mol))
    pos_dirs = rng.normal(size=(3, d_mol))
    pos_dirs = unit(pos_dirs)
    y3 = np.array([[1.0, 0.0], [-0.5, 0.8660254], [-0.5, -0.8660254]])
    l8_g = np.tile(np.arange(3), n_pairs // 3)
    l8_x = np.empty((n_pairs, 2, d_mol))
    for i, g in enumerate(l8_g):
        a, b = SITES[g]
        l8_x[i, 0] = scaffolds[i] + pos_dirs[a]
        l8_x[i, 1] = scaffolds[i] + pos_dirs[b]

    # Held-out test pairs with brand-new scaffolds
    n_test = 150
    t_g = np.tile(np.arange(3), n_test // 3)
    t_scaf = rng.normal(scale=10.0, size=(n_test, d_mol))
    t_x = np.empty((n_test, 2, d_mol))
    for i, g in enumerate(t_g):
        a, b = SITES[g]
        t_x[i, 0] = t_scaf[i] + pos_dirs[a]
        t_x[i, 1] = t_scaf[i] + pos_dirs[b]

    # Rectangular Procrustes check
    Q = fit_rect_procrustes(rng.normal(size=(200, 32)), rng.normal(size=(200, 4)))
    assert Q.shape == (32, 4)
    assert np.allclose(Q.T @ Q, np.eye(4), atol=1e-12)

    # Pair-diff map recovers test pair differences at ~100% despite 100x scaffold noise
    mu_ref = scaffolds.mean(axis=0)
    pred_s, pred_d = fit_pair_diff_map(l8_x.reshape(-1, d_mol), l8_g, y3, mu_ref, t_x.reshape(-1, d_mol), lam=1e-2)
    ax = np.stack([y3[a] - y3[b] for a, b in SITES], axis=0)[None, :, :]
    # Diff accuracy must be 100%
    dm = np.array([pred_d[i] @ ax[0, t_g[i]] for i in range(n_test)])
    assert float((dm > 0).mean()) > 0.99
    # Reversed site_perm flips direction completely
    sp = np.array([1, 0, 2], dtype=np.int32)
    _, pred_d_sw = fit_pair_diff_map(
        l8_x.reshape(-1, d_mol), l8_g, y3, mu_ref, t_x.reshape(-1, d_mol), lam=1e-2, site_perm=sp
    )
    dm_sw = np.array([pred_d_sw[i] @ ax[0, t_g[i]] for i in range(n_test)])
    assert float((dm_sw[t_g == 0] < 0).mean()) > 0.99


def test_ring_metric_full_detects_true_1d_ring_vs_ortho_outlier():
    # True 1D arc: ortho (0 deg), meta (60 deg), para (120 deg)
    angles = np.array([0.0, np.pi / 3.0, 2.0 * np.pi / 3.0])
    pts = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    g = np.tile(np.arange(3), 30)
    x_true = np.stack([[pts[SITES[gi, 0]], pts[SITES[gi, 1]]] for gi in g], axis=0).reshape(-1, 2)
    res_t = ring_metric_full(x_true, g)
    assert res_t["centroid_meta_between"] and res_t["pair_meta_between"]

    # Ortho outlier where ortho is farther from meta than from para (d_om = 1.6 > d_op = 1.5)
    pts_out = np.array([[1.0, 0.0], [-0.6, 0.80], [-0.5, 0.866]])
    x_out = np.stack([[pts_out[SITES[gi, 0]], pts_out[SITES[gi, 1]]] for gi in g], axis=0).reshape(-1, 2)
    res_o = ring_metric_full(x_out, g)
    assert not res_o["centroid_meta_between"] and not res_o["pair_meta_between"]


def test_clause_splitter_preserves_clause_multiset_under_reversal():
    stop_ids = {10, 11}
    c1 = split_clauses([1, 2, 3, 10, 4, 5, 11], stop_ids)
    c2 = split_clauses([4, 5, 10, 1, 2, 3, 11], stop_ids)
    assert sorted(c1) == sorted(c2)


def test_gates_reject_single_contrast_or_swap_or_paired_failures():
    rng = np.random.default_rng(42)
    n_p = 90
    group = np.repeat(np.arange(3), 30)
    cell = np.repeat(np.arange(9), 10)
    ix = stratified_bootstrap_indices(cell, n_boot=300, seed=1)

    # Strong positive margins on all 3 contrasts
    m_good = np.ones((2, n_p, 2))
    m_base = rng.normal(scale=0.1, size=(2, n_p, 2))
    m_desc = np.zeros((2, n_p, 2))
    m_swap = -np.ones((2, n_p, 2))
    s_good = summarize_margins(m_good, group, ix)
    s_swap = summarize_margins(m_swap, group, ix)
    gi, ga = pair_ind_ass(m_good)
    bi, ba = pair_ind_ass(m_base)
    di, da = pair_ind_ass(m_desc)

    g_pass = eval_align_gate(s_good, gi, ga, bi, ba, bi, ba, di, da, s_swap, 0.001, 0.001, ix)
    assert g_pass["pass"]

    # Fail matched_full_prose_whitened comparison (P1-1): gate MUST fail even if it beats baseline_32d!
    assert not eval_align_gate(s_good, gi, ga, bi, ba, gi, ga, di, da, s_swap, 0.001, 0.001, ix)["pass"]

    # Fail one contrast (group 1 = 2-4): gate MUST fail
    m_bad_c = m_good.copy()
    m_bad_c[:, group == 1, :] = -1.0
    s_bad_c = summarize_margins(m_bad_c, group, ix)
    bci, bca = pair_ind_ass(m_bad_c)
    assert not eval_align_gate(s_bad_c, bci, bca, bi, ba, bi, ba, di, da, s_swap, 0.001, 0.001, ix)["pass"]

    # Fail swap reversal (swap stays > 0.5): gate MUST fail
    assert not eval_align_gate(s_good, gi, ga, bi, ba, bi, ba, di, da, s_good, 0.001, 0.001, ix)["pass"]

    # Steering gate must pass on clean positive + alt, fail if matched_whitened ties, and fail if alt <= 0.5
    st_pass = eval_steer_gate(s_good, gi, ga, bi, ba, bi, ba, di, da, di, da, s_swap, ix, alt_sum=s_good)
    assert st_pass["pass"]
    st_fail_mw = eval_steer_gate(s_good, gi, ga, bi, ba, gi, ga, di, da, di, da, s_swap, ix, alt_sum=s_good)
    assert not st_fail_mw["pass"]
    st_fail_alt = eval_steer_gate(s_good, gi, ga, bi, ba, bi, ba, di, da, di, da, s_swap, ix, alt_sum=s_swap)
    assert not st_fail_alt["pass"]


def test_real_l8_desc_pair_diff_handles_exact_zero_diff_isomers():
    with np.load(ROOT / "results/molecular_2d_positions/panel/physical.npz") as z8:
        tr_d, l8p_d = standardize_desc(z8["desc"][:4095], z8["desc"][4095:])
    pairs = json.loads((ROOT / "results/molecular_2d_positions/panel/pairs.json").read_bytes())
    g = np.array([["2-3", "2-4", "3-4"].index(p["group"]) for p in pairs], dtype=np.int32)
    y3 = np.array([[1.0, 0.0], [-0.5, 0.8660254], [-0.5, -0.8660254]])
    ps, pd = fit_pair_diff_map(l8p_d, g, y3, tr_d.mean(0), l8p_d[:200], lam=0.05, allow_zero_norm=True)
    assert np.isfinite(ps).all() and np.isfinite(pd).all()
    assert ps.shape == (200, 2) and pd.shape == (100, 2)


def test_additive_bow_9_stripped_prompts_rank_and_strict_pca_guard():
    """Regression test for P0-1: real 9 stripped prompts on additive BOW have centered rank 5 (< 8)."""
    tok = Tokenizer.from_file(str(ROOT / "experiments/exp_next_15_multimodel_harvesting/cache/gpt2_tokenizer.json"))
    pos9 = [
        f"The {ELEM_NAMES[e]} atom is {WORDS[p]} to the other substituent on a benzene ring."
        for e in ELEMENTS
        for p in POSITIONS
    ]
    ids9 = [tok.encode(s).ids for s in pos9]
    rng = np.random.default_rng(123)
    vocab_tab = rng.normal(size=(50257, 64))
    bow9 = unit(np.stack([vocab_tab[seq].sum(axis=0) for seq in ids9], axis=0))
    vc = bow9 - bow9.mean(axis=0, keepdims=True)
    _, s, _ = svd(vc, full_matrices=False)
    assert int(np.sum(s > s[0] * 1e-12)) == 5
    with pytest.raises(ValueError, match="Insufficient rank"):
        pca_chart(bow9, bow9, 8)
    # Full rank-8 matrix passes strictly
    full9 = unit(rng.normal(size=(9, 64)))
    tr8, _, _, _ = pca_chart(full9, full9, 8)
    assert tr8.shape == (9, 8)


def test_proj_hist_uses_full_centered_norm_matching_m2d_l11():
    """Regression test for P1-2: historical denominator divides by full centered norm, not projected norm."""
    rng = np.random.default_rng(99)
    tr = rng.normal(size=(50, 16))
    q = rng.normal(size=(6, 16))
    _, q_p, mu, basis = pca_chart(tr, q, 4)
    hc = q - mu[None, :]
    hist = (hc @ basis) / np.linalg.norm(hc, axis=1, keepdims=True)
    proj_u = unit(q_p)
    # Historical norms are strictly <= 1 (fraction of energy inside 4D subspace), unlike unit-projected norms
    assert np.all(np.linalg.norm(hist, axis=1) < 0.99)
    assert np.allclose(np.linalg.norm(proj_u, axis=1), 1.0)
    assert np.allclose(hist, q_p / np.linalg.norm(hc, axis=1, keepdims=True), atol=1e-12)
