"""
Unit and mathematical-invariant tests for `zero_nn.generative_gauge_lm`
(mirroring Lean 4 Waves 27-29 theorems + end-to-end pure-physics fit/score/generate).
"""
from __future__ import annotations

import math
import numpy as np
import pytest

from zero_nn.generative_gauge_lm import (
    FixedP2TensorSketchState,
    GaussDelimiterChargeState,
    MobiusSchurMultipoleRing,
    PurePhysicsGenerativeManifold,
    ZeroTaxBornDensityState,
    analyze_gauge_operator,
    effective_rank,
    gauge_commutator_ratio,
    make_orthogonal_bank,
    mobius_invert_schur_chain,
    renyi2_purity,
    soft_dirichlet_floor,
    sparse_p2_spherical_lift,
    split_uv_ir_log_ratio,
    unit_rows,
    zero_tax_excess_born,
)


def test_split_uv_ir_zero_partition_drift_and_exact_bayes_restoration() -> None:
    """Mirrors Wave 29 Thm 4: sum(p_ir * exp(Delta)) == 1 and exact Bayes recovery."""
    rng = np.random.default_rng(7)
    p_ir = rng.dirichlet(np.ones(12))
    counts = np.array([0, 5, 0, 12, 1, 0, 3, 0, 0, 8, 0, 2], dtype=np.float64)
    rt = float(np.sum(counts))
    alpha = 8.0

    delta = split_uv_ir_log_ratio(counts, rt, p_ir, alpha=alpha)
    restored = p_ir * np.exp(delta)
    expected = (counts + alpha * p_ir) / (rt + alpha)

    assert np.allclose(restored, expected, atol=1e-12)
    assert math.isclose(float(np.sum(restored)), 1.0, abs_tol=1e-12)
    # Zero-count novel context -> delta == 0 identically
    delta_zero = split_uv_ir_log_ratio(np.zeros_like(counts), 0.0, p_ir, alpha=alpha)
    assert np.allclose(delta_zero, 0.0, atol=1e-12)
    # Exact IR match (c = rt * p_ir) -> delta == 0 identically
    delta_exact = split_uv_ir_log_ratio(rt * p_ir, rt, p_ir, alpha=alpha)
    assert np.allclose(delta_exact, 0.0, atol=1e-12)


def test_mobius_schur_telescoping_conservation_and_no_double_counting() -> None:
    """Mirrors Wave 29 Thm 1: sum(K_orth) == K^(1) <= 1, zero double-counting."""
    rng = np.random.default_rng(11)
    factors = [rng.uniform(0.0, 1.0, size=64) for _ in range(4)]
    chain, orth = mobius_invert_schur_chain(factors)

    assert len(chain) == 4 and len(orth) == 4
    for ko in orth:
        assert np.all(ko >= -1e-15)
    telescoped = sum(orth)
    assert np.allclose(telescoped, chain[0], atol=1e-12)
    assert np.all(telescoped <= 1.0 + 1e-12)
    # Raw sum overcounts a top-order exact match by factor m = 4
    f_exact = [np.ones(3), np.ones(3), np.ones(3), np.ones(3)]
    c_ex, o_ex = mobius_invert_schur_chain(f_exact)
    assert np.allclose(sum(c_ex), 4.0)
    assert np.allclose(o_ex[0], 0.0) and np.allclose(o_ex[1], 0.0) and np.allclose(o_ex[2], 0.0)
    assert np.allclose(o_ex[3], 1.0)


def test_zero_tax_excess_born_and_soft_dirichlet_floor_ceiling() -> None:
    """Mirrors Wave 29 Thm 2: zero unseen/hub tax + universal NLL ceiling."""
    born = np.array([0.0, 0.0, 0.25, 0.10, 0.0])
    sal = np.array([0.0, 1.0, 0.0, 1.0, 1.0])
    e_pos = zero_tax_excess_born(born, sal, gain=0.6, scale=200.0)

    assert np.all(e_pos >= 0.0)
    assert e_pos[0] == 0.0  # unseen hub
    assert e_pos[1] == 0.0  # unseen content -> zero tax!
    assert e_pos[2] == 0.0  # seen closed-class hub -> zero distortion!
    assert e_pos[3] > 0.0   # seen salient content -> strictly boosted!
    assert e_pos[4] == 0.0  # unseen content -> pairwise log-odds with idx 1 unchanged!

    # Universal NLL ceiling under Soft Dirichlet Floor even when p_raw collapses to 0
    p_raw = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    p_bg = np.array([0.4, 0.2, 0.2, 0.1, 0.1])
    eps = 0.01
    p_safe = soft_dirichlet_floor(p_raw, p_bg, eps=eps)
    assert math.isclose(float(np.sum(p_safe)), 1.0, abs_tol=1e-12)
    assert np.all(-np.log(p_safe) <= -np.log(eps * p_bg) + 1e-12)


def test_busch_gleason_born_linear_trace_equivalence_and_antipodal_survival() -> None:
    """Mirrors Wave 28 Thm 1: O(V*D) linear-trace == Tr(rho E) and beats Vector EMA on antipodes."""
    # Concrete D = 4 orthogonal + antipodal witness
    psi = np.eye(4, dtype=np.float32)
    psi_ext = np.vstack([psi, -psi[0:1]])  # token 4 = -token 0 (antipodal!)
    sh = np.full(5, 8.0, dtype=np.float64)
    state = ZeroTaxBornDensityState(psi_ext, sh, lams=(1.0,), lam_weights=(1.0,))
    state.observe(0)
    state.observe(4)  # antipodal pair cancels vector EMA to 0!

    # Vector EMA cancels identically to zero
    v_ema = 0.5 * (psi_ext[0] + psi_ext[4])
    assert float(np.linalg.norm(v_ema)) == 0.0

    # Busch-Gleason density matrix gives exact 1.0 on token 0 & 4, 0.0 on orthogonal tokens 1..3
    b1 = state.blended_born(1)
    assert math.isclose(float(b1[0]), 1.0, abs_tol=1e-6)
    assert math.isclose(float(b1[4]), 1.0, abs_tol=1e-6)
    assert np.allclose(b1[1:4], 0.0, atol=1e-6)

    # Effective rank of uniform 4-state orthogonal density matrix is exactly 4.0
    rho_u = 0.25 * np.eye(4)
    assert math.isclose(effective_rank(rho_u), 4.0, abs_tol=1e-12)
    assert math.isclose(renyi2_purity(np.full(4, 0.25)), 0.25, abs_tol=1e-12)


def test_gauss_law_delimiter_charge_conservation() -> None:
    """Mirrors Wave 28 Thm 3: balanced loop closes back to 0, open scope boosts closing delimiter."""
    g = GaussDelimiterChargeState(
        open_paren_ids=frozenset({1}),
        close_paren_ids=frozenset({2}),
        quote_ids=frozenset({3}),
        eq_ids=frozenset({4}),
        newline_ids=frozenset({5}),
        eos_id=0,
    )
    # Closed initially -> closing paren penalized
    lg0 = np.zeros(8, dtype=np.float64)
    g.apply_energy_(lg0)
    assert lg0[2] < 0.0 and lg0[3] < 0.0

    # Open nested paren + quote -> both boosted
    for t in (1, 1, 3):
        g.observe(t)
    assert g.q_paren == 2 and g.q_quote == 1
    lg1 = np.zeros(8, dtype=np.float64)
    g.apply_energy_(lg1)
    assert lg1[2] > 0.0 and lg1[3] > 0.0

    # Balanced closure returns identically to (0, 0)
    for t in (2, 2, 3):
        g.observe(t)
    assert g.q_paren == 0 and g.q_quote == 0


def test_fixed_p2_tensor_sketch_zero_ring_entity_echo() -> None:
    """Mirrors Wave 28 Thm 4 & Wave 29 Thm 3: fixed O(1) memory recovers exact phrase echoes."""
    rng = np.random.default_rng(42)
    v, d = 40, 64
    psi = unit_rows(rng.standard_normal((v, d))).astype(np.float32)
    sh = np.full(v, 8.0, dtype=np.float64)
    sk = FixedP2TensorSketchState(psi, sh, r_feat=512, lam=0.999, seed=1234)

    # Observe a repeated 3-token entity phrase (5 -> 12 -> 27) amidst filler tokens
    seq = [1, 2, 5, 12, 27, 3, 4, 6, 7, 5, 12, 27, 8, 9, 5, 12]
    for t in seq:
        sk.observe(t)
    e_ts, mix_terms = sk.query()
    assert int(np.argmax(e_ts)) == 27
    assert len(mix_terms) >= 2
    # Fixed-memory Born readout peaks sharply on token 27
    assert int(np.argmax(mix_terms[1][0])) == 27


def test_gauge_operator_diagnostics_and_commutator() -> None:
    """Verifies chiral skew ratio, parallel-copy trace, and non-Abelian commutator ratio."""
    eye4 = np.eye(4)
    diag_eye = analyze_gauge_operator(eye4)
    assert math.isclose(diag_eye["chiral_skew_ratio"], 0.0, abs_tol=1e-12)
    assert math.isclose(diag_eye["copy_trace"], 1.0, abs_tol=1e-12)
    assert math.isclose(diag_eye["participation_ratio"], 4.0, abs_tol=1e-12)

    skew2 = np.array([[0.0, -1.0], [1.0, 0.0]])
    diag_skew = analyze_gauge_operator(skew2)
    assert math.isclose(diag_skew["chiral_skew_ratio"], 1.0, abs_tol=1e-12)
    assert math.isclose(diag_skew["copy_trace"], 0.0, abs_tol=1e-12)

    # Pauli-like non-commuting pair -> commutator ratio >> 0
    sx = np.array([[0.0, 1.0], [1.0, 0.0]])
    sz = np.array([[1.0, 0.0], [0.0, -1.0]])
    assert gauge_commutator_ratio(sx, sz) > 1e6  # anticommutator == 0!


def test_end_to_end_pure_physics_manifold_fit_score_and_generate() -> None:
    """
    End-to-end pure-NumPy test on a synthetic structured non-Abelian + recurring-phrase corpus:
    verifies all 4 operating modes (`pure_continuous`, `cache_free`, `zero_ring`, `full_mobius`),
    low-rank clique saturation lift (`cache_free < pure_continuous`), fixed-memory zero-ring
    entity discovery (`zero_ring << cache_free`), Mobius Schur ring (`full_mobius < zero_ring`),
    and deterministic pure-physics generation.
    """
    rng = np.random.default_rng(2026)
    vocab_size = 56
    # 10 disjoint 3-token cliques (exceeds rank = 4 -> exercises Wave 27 Thm 2 rank saturation!)
    phrases = [[2 + 4 * k, 3 + 4 * k, 4 + 4 * k] for k in range(10)]
    train_seq: list[int] = []
    for _ in range(500):
        ph = phrases[int(rng.integers(0, len(phrases)))]
        train_seq.extend(ph)
        train_seq.append(int(rng.integers(0, 2)))

    # Eval A: Pure in-distribution cliques (tests low-rank IR vs Split-UV/IR cache_free!)
    eval_local: list[int] = []
    for _ in range(30):
        eval_local.extend(phrases[int(rng.integers(0, len(phrases)))])
        eval_local.append(int(rng.integers(0, 2)))

    # Eval B: Held-out document with a brand-new recurring entity [46, 47, 48, 49] unseen in train!
    eval_doc: list[int] = []
    for _ in range(18):
        eval_doc.extend(phrases[int(rng.integers(0, len(phrases)))])
        eval_doc.extend([46, 47, 48, 49])

    model = PurePhysicsGenerativeManifold.fit(
        np.asarray(train_seq, dtype=np.int32),
        vocab_size=vocab_size,
        rank=4,
        n_gauge=8,
        n_class_gauge=6,
        gauge_dim=6,
        n_hub_targets=12,
        r_sketch=256,
    )

    # 1. Under rank saturation (10 cliques > rank 4), Split-UV/IR cache_free crushes pure_continuous!
    loc_cont = model.score_sequence(eval_local, mode="pure_continuous", warmup=4)
    loc_cf = model.score_sequence(eval_local, mode="cache_free", warmup=4)
    assert loc_cont["ppl"] < vocab_size
    assert loc_cf["ppl"] < loc_cont["ppl"]
    assert loc_cf["top1"] > loc_cont["top1"]

    # 2. On novel recurring document entities, Zero-Ring O(1) & Full Mobius crush cache_free!
    s_cf = model.score_sequence(eval_doc, mode="cache_free", warmup=4)
    s_0r = model.score_sequence(eval_doc, mode="zero_ring", warmup=4)
    s_full = model.score_sequence(eval_doc, mode="full_mobius", warmup=4)
    assert s_0r["ppl"] < 0.25 * s_cf["ppl"]
    assert s_full["ppl"] < s_0r["ppl"]
    assert s_full["top1"] > 0.70

    # 3. Deterministic pure-physics generation completes clique [2, 3] -> 4 cleanly
    gen = model.generate([2, 3], max_new_tokens=6, mode="full_mobius", temperature=0.0, seed=0)
    assert len(gen) == 8
    assert gen[2] == 4
