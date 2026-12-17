"""Unit tests for M2D-L11 mathematical invariants, zero-leakage packaging, and scoring."""
from __future__ import annotations

import numpy as np
import pytest

from experiments.molecular_2d_llm_positions.analyze import (
    analyze_part_a,
    steering_margins_from_lp,
    summarize_margins,
    stratified_bootstrap_indices,
)
from experiments.molecular_2d_llm_positions.prepare import (
    make_position_variants,
    reorder_prose_position_last,
)
from experiments.molecular_2d_llm_positions.run_gpu import (
    fit_procrustes,
    pca_chart,
    ring_metric_distances,
    run_part_b_for_layer,
    score_margins,
    unit,
    within_element_shuffle,
)


def test_reorder_and_variants_preserve_words():
    s = (
        "The fluorine atom is ortho to the other substituent on a benzene ring. "
        "This compound has 12 carbon atoms. It has 2 rings and 1 rotatable bonds."
    )
    r = reorder_prose_position_last(s, 2)
    assert r.endswith("The fluorine atom is ortho to the other substituent on a benzene ring.")
    assert sorted(r.split()) == sorted(s.split())
    variants = make_position_variants(s, 2)
    assert len(variants) == 3
    assert " is ortho to " in variants[0]
    assert " is meta to " in variants[1]
    assert " is para to " in variants[2]


def test_procrustes_exact_recovery_and_swap_reversal():
    rng = np.random.default_rng(12345)
    n_refs = 90
    d = 16
    # Synthetic 3-class positional geometry on an orthogonal rotation of 3D + noise.
    ref_pos = np.repeat(np.array([2, 3, 4], dtype=np.int32), n_refs // 3)
    ref_elem = np.tile(np.array([0, 1, 2], dtype=np.int32), n_refs // 3)
    site_dirs = np.eye(3, d)
    ref_live = unit(site_dirs[ref_pos - 2] * 3.0 + rng.standard_normal((n_refs, d)) * 0.2)

    # Apply random orthogonal rotation into synthetic LLM hidden space (dim 48).
    d_llm = 48
    q_true, _ = np.linalg.qr(rng.standard_normal((d_llm, d)))
    # Build 3 variants for each ref: true pos puts the position signal in the chosen variant slot!
    h_ref_3 = np.empty((n_refs, 3, d_llm), dtype=np.float64)
    base_noise = rng.standard_normal((n_refs, d)) * 0.15
    for v in range(3):
        h_ref_3[:, v, :] = (site_dirs[v][None, :] * 3.0 + base_noise) @ q_true.T

    # 30 test pairs across 3 contrasts.
    l9_group = np.repeat(np.array([0, 1, 2], dtype=np.int32), 10)
    sites_map = np.array([[0, 1], [0, 2], [1, 2]])
    q_sites = sites_map[l9_group].reshape(-1)
    q_live = unit(site_dirs[q_sites] * 3.0 + rng.standard_normal((len(q_sites), d)) * 0.2)
    # 25 probe triplets (75 vectors) aligned with site_dirs @ q_true.T.
    h_probes = np.tile(site_dirs @ q_true.T, (25, 1)) + rng.standard_normal((75, d_llm)) * 0.05

    # Descriptor control: constant within pair except noise-free 0 -> test with 1 random dim.
    ref_desc = rng.standard_normal((n_refs, 15))
    q_desc = np.repeat(rng.standard_normal((len(l9_group), 15)), 2, axis=0)

    mol = dict(
        ref_live=ref_live,
        ref_fixed=ref_live,
        ref_desc=ref_desc,
        ref_pos=ref_pos,
        ref_elem=ref_elem,
        q_live=q_live,
        q_fixed=q_live,
        q_desc=q_desc,
        l9_group=l9_group,
    )
    # Use AXES=8 for tiny synthetic dimension via monkeypatch.
    import experiments.molecular_2d_llm_positions.run_gpu as rg
    old_axes = rg.AXES
    rg.AXES = 8
    try:
        out = run_part_b_for_layer(h_ref_3, h_ref_3[np.arange(n_refs), ref_pos - 2], h_probes, mol, run_perms=False)
    finally:
        rg.AXES = old_axes

    assert float((out["margins_live"][:8] > 0).mean()) > 0.95
    assert float((out["margins_swap"][:8] > 0).mean()) < 0.05
    assert 0.35 <= float((out["margins_desc"][:8] > 0).mean()) <= 0.65


def test_steering_prior_calibration_cancels_constant_bias():
    group = np.repeat(np.array([0, 1, 2], dtype=np.int32), 10)
    unp = np.array([-1.0, -5.0, -10.0] * 3, dtype=np.float32)  # huge length/prior bias!
    # Unpatched arm should give exact 0.0 margin (50% credit) when prior-calibrated.
    lp_unp_full = np.broadcast_to(unp[None, :], (60, 9))
    m_cal = steering_margins_from_lp(lp_unp_full, unp, group, (0, 3), prior_calibrated=True)
    assert np.allclose(m_cal, 0.0)

    # Adding +0.5 shift to true site gives 100% prior-calibrated individual accuracy despite huge prior bias.
    lp_steered = lp_unp_full.copy()
    sites_map = np.array([[0, 1], [0, 2], [1, 2]])
    true_sites = sites_map[group].reshape(-1)
    lp_steered[np.arange(60), true_sites] += 0.5
    m_raw = steering_margins_from_lp(lp_steered, unp, group, (0, 3), prior_calibrated=False)
    m_cal2 = steering_margins_from_lp(lp_steered, unp, group, (0, 3), prior_calibrated=True)
    assert float((m_cal2 > 0).mean()) == 1.0
    assert float((m_raw > 0).mean()) < 1.0  # raw is distorted by the constant bias!
    # Forced paired assignment is invariant to constant bias!
    assert np.allclose(m_raw.sum(axis=2), m_cal2.sum(axis=2))


def test_ring_metric_and_part_a_exact_permutations():
    # 1D arc on circle: ortho=0 deg, meta=60 deg, para=120 deg -> meta strictly between.
    angles = np.deg2rad([0.0, 60.0, 120.0])
    pts = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    rm = ring_metric_distances(pts)
    assert rm["meta_strictly_between"]
    assert rm["d_ortho_para"] > rm["d_ortho_meta"]

    # Part A identity should rank strictly 1st of 6 on perfect similarity matrix.
    sim = np.broadcast_to(np.eye(3)[None, :, :], (15, 3, 3))
    res = analyze_part_a(sim)
    assert res["individual_acc"] == 1.0
    assert res["identity_strictly_first"]
    assert abs(np.mean(list(res["all_mappings"].values())) - 0.5) < 1e-12


def test_within_element_shuffle_preserves_elements():
    elem = np.repeat(np.array([0, 1, 2]), 50)
    idx = within_element_shuffle(np.random.default_rng(7), elem)
    assert np.array_equal(elem[idx], elem)
    assert not np.array_equal(idx, np.arange(len(elem)))


def test_locked_prompts_pass_word_boundary_filter():
    import json, re
    from experiments.molecular_2d_llm_positions.prepare import (
        ROOT,
        STEERING_CONTINUATIONS,
    )
    forbidden_re = re.compile(r"\b(ortho|meta|para)\b", re.IGNORECASE)
    for rel in ("experiments/molecular_2d_wording/prompts.json", "experiments/molecular_2d_text_only/prompts.json"):
        data = json.loads((ROOT / rel).read_bytes())
        for k, triplet in data.items():
            for s in triplet:
                assert not forbidden_re.search(s), (rel, k, s)
                assert not any(c.isdigit() for c in s), (rel, k, s)
    for key in ("unfamiliar_primary", "unfamiliar_alt"):
        for s in STEERING_CONTINUATIONS[key]:
            assert not forbidden_re.search(s), (key, s)
            assert not any(c.isdigit() for c in s), (key, s)
    # Confirm whole-word triggers still reject true labels while allowing 'separated'.
    assert forbidden_re.search("at the para position")
    assert not forbidden_re.search("separated by one carbon")

