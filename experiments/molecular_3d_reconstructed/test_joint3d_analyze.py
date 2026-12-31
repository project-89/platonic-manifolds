"""CPU unit tests for M3D-27 (joint3d01) statistical tests, Holm-4 adjustment, and surgical flip matrix."""
from __future__ import annotations

import numpy as np

from experiments.molecular_3d_reconstructed.joint3d_analyze import (
    _eval_fc_scores_per_component,
    _eval_surgical_matrix_real,
    _eval_track_b_arm,
    _reassignment_perm_test_track_a,
    _reassignment_perm_test_track_b,
    bernoulli_kl_upper_pval,
    discordant_sign_pval,
    holm_adjust,
)
from experiments.molecular_3d_reconstructed.joint3d_gpu import _deterministic_within_order_pair_perm
from experiments.molecular_3d_reconstructed.joint3d_prompts import JOINT_COMBOS_8


def test_bernoulli_kl_and_discordant_and_holm() -> None:
    p_hi = bernoulli_kl_upper_pval(np.ones(96), 0.65)
    assert p_hi < 1e-10
    p_null = bernoulli_kl_upper_pval(np.full(96, 0.50), 0.65)
    assert p_null == 1.0

    a = np.array([1.0] * 40 + [0.0] * 10)
    b = np.array([0.0] * 40 + [0.0] * 10)
    ds = discordant_sign_pval(a, b)
    assert ds["wins"] == 40 and ds["losses"] == 0 and ds["ties"] == 10
    assert ds["p_value"] < 1e-10

    # Negative mean diff returns p = 1.0
    ds_neg = discordant_sign_pval(b, a)
    assert ds_neg["p_value"] == 1.0

    adj = holm_adjust({"J1": 0.001, "J2": 0.01, "J3": 0.04, "J4": 1.0})
    assert abs(adj["J1"] - 0.004) < 1e-12
    assert abs(adj["J2"] - 0.03) < 1e-12
    assert abs(adj["J3"] - 0.08) < 1e-12
    assert adj["J4"] == 1.0


def test_surgical_flip_matrix_and_track_b_eval() -> None:
    # 16 pairs (32 mols), perfect base predictions, surgical single-dial flips on each axis
    true_idx = np.tile(np.arange(8, dtype=np.int32), 4)
    n = len(true_idx)
    base = np.zeros((n, 8), dtype=np.float64)
    for i, t in enumerate(true_idx):
        base[i, t] = 2.0

    flips = []
    for axis in range(3):
        f = np.zeros((n, 8), dtype=np.float64)
        for i, t in enumerate(true_idx):
            bits = list(JOINT_COMBOS_8[int(t)])
            bits[axis] = 1 - bits[axis]
            f_idx = 4 * bits[0] + 2 * bits[1] + bits[2]
            f[i, f_idx] = 2.0
        flips.append(f)

    ev = _eval_fc_scores_per_component(base, base, true_idx)
    assert ev["joint8"] == 1.0 and ev["both_correct"] == 1.0

    surg = _eval_surgical_matrix_real(base, base, flips, flips, true_idx)
    M = np.array(surg["M_flip_matrix"])
    assert np.allclose(M, np.eye(3))
    assert surg["counterfactual_target_acc"] == [1.0, 1.0, 1.0]

    # Track B partner exchange reversal check
    tst_g = np.array([0, 1, 2], dtype=np.int32)  # (o,m), (o,p), (m,p)
    txts_live = [" ortho position.", " meta position.", " ortho position.", " para position.", " meta position.", " para position."]
    txts_pe = [" meta position.", " ortho position.", " para position.", " ortho position.", " para position.", " meta position."]
    ev_l = _eval_track_b_arm(txts_live, tst_g)
    ev_pe = _eval_track_b_arm(txts_pe, tst_g)
    assert ev_l["exact3"] == 1.0 and ev_l["both_correct"] == 1.0
    assert ev_pe["exact3"] == 0.0 and ev_pe["reversed_both_correct"] == 1.0


def test_within_stratum_reassignments_and_gpu_perm_invariance() -> None:
    # 24 pairs (4 per each of 6 orders, balanced across P x C)
    prim_ord = np.repeat(np.arange(6, dtype=np.int32), 4)
    mol_perm = _deterministic_within_order_pair_perm(prim_ord, "test_seed")
    pair_perm = mol_perm[0::2] // 2
    # Must preserve primary_order_idx identically for every pair and pair adjacency (2i, 2i+1)
    assert np.array_equal(prim_ord[pair_perm], prim_ord)
    assert np.array_equal(mol_perm[1::2], mol_perm[0::2] + 1)

    # Track A within-order permutation p-value << 0.01 for perfect signal
    true_idx = np.empty(48, dtype=np.int32)
    for pi in range(24):
        pc = pi % 4
        true_idx[2 * pi] = 2 * pc
        true_idx[2 * pi + 1] = 2 * pc + 1
    score = np.zeros((48, 8), dtype=np.float64)
    for i, t in enumerate(true_idx):
        score[i, t] = 3.0
    pa = _reassignment_perm_test_track_a(score, score, true_idx, prim_ord, "test_a")
    assert pa["observed_joint8"] == 1.0
    assert pa["p_value"] < 0.001
    assert pa["stratified_by"] == "primary_order_idx"

    # Track B within-halogen permutation p-value << 0.01 for perfect signal (18 pairs: 6 per halogen)
    tst_g = np.tile(np.array([0, 1, 2], dtype=np.int32), 6)
    tst_el = np.repeat(np.array(["F", "Cl", "Br"]), 6)
    site_names = ("ortho", "meta", "para")
    pairs_sites = [(0, 1), (0, 2), (1, 2)]
    txts = []
    for g in tst_g:
        a, b = pairs_sites[int(g)]
        txts.append(f" {site_names[a]} position.")
        txts.append(f" {site_names[b]} position.")
    pb = _reassignment_perm_test_track_b(txts, tst_g, tst_el, "test_b")
    assert pb["observed_exact3"] == 1.0
    assert pb["p_value"] < 0.001
    assert pb["stratified_by"] == "halogen_element"


def test_j2_j3_unpatched_tile_mismatch_and_j1_replay_equiv_enforced() -> None:
    # Verify analyzer source inspects `unpatched.tile_mismatch_unpatched` (NOT patched arm) and enforces gpu_replay_equiv_ok!
    from pathlib import Path

    src = Path(__file__).with_name("joint3d_analyze.py").read_text(encoding="utf-8")
    assert 'tb_olmo["unpatched"]["tile_mismatch_unpatched"] == 0' in src
    assert 'tb_qwen["unpatched"]["tile_mismatch_unpatched"] == 0' in src
    assert "and gpu_replay_equiv_ok" in src
