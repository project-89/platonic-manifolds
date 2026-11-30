"""
Fast CPU unit & mathematical invariant tests for `zero_nn/fiber_bundle_lm.py`.
Verifies:
  1. Exact 0.0e+00 causality of `rollout_causal_semantic_base` (mutating future tokens or
     subsequent articles produces bit-exact zero change at every earlier step).
  2. Train-mean cone centering removes background bias while keeping inactive rows zero.
  3. Exact Chen & Goodman (1999) MKN-3 and non-standard 4-gram→raw-MKN-3 unit probability sums (< 1e-14 in float64)
     across every evaluation context, including unseen bigrams/trigrams and block starts.
  4. Exact canonical Boltzmann-Gibbs Fiber-Bundle normalization (< 1e-14 in float64) and
     exact reduction to MKN-3 / non-standard 4-gram→MKN-3 when beta_base = beta_fib = 0, tau_base = 1.
"""

from __future__ import annotations

import numpy as np

from zero_nn.fiber_bundle_lm import (
    build_centered_semantic_atlas,
    build_exact_mkn_prob_batch,
    fit_mkn3_eval_tables,
    fit_mkn4_eval_tables,
    mkn_discounts_from_counts,
    rollout_causal_semantic_base,
    score_gibbs_fiber_bundle_cpu64,
)


def test_causal_semantic_base_exact_zero_future_leakage_and_article_reset() -> None:
    rng = np.random.default_rng(7)
    V, d = 64, 16
    U = rng.standard_normal((V, d)).astype(np.float32)
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    # Add an explicit common cone bias so centering is non-trivial
    cone = np.zeros(d, dtype=np.float32)
    cone[0] = 3.0
    U_biased = U + cone[None, :]
    U_biased /= np.linalg.norm(U_biased, axis=1, keepdims=True)
    U_biased[63] = 0.0  # Inactive token

    counts = rng.integers(1, 500, size=V)
    counts[63] = 0
    U_sem, sif_w, u_bar = build_centered_semantic_atlas(U_biased, counts, eos_id=63, sif_a=1e-2, center=True)
    assert np.allclose(U_sem[63], 0.0), "Inactive token must remain exact zero"
    assert float(np.linalg.norm(u_bar)) > 0.5
    # Active rows are exact unit vectors
    act_norms = np.linalg.norm(U_sem[:63], axis=1)
    assert float(np.max(np.abs(act_norms - 1.0))) < 1e-6

    art1 = [np.array([1, 2, 3, 4, 5, 6, 7], dtype=np.int32), np.array([8, 9, 10, 11, 12], dtype=np.int32)]
    art2 = [np.array([20, 21, 22, 23, 24, 25], dtype=np.int32)]
    p2_a, p1_a, c_a, t_a, B_a = rollout_causal_semantic_base([art1, art2], U_sem, sif_w, decay_lambda=0.95)

    # Perturb ENTIRE suffix from index 5 onward (and entire art1[1]) and verify rows 0..3 (steps t=1..4)
    # are bit-exact identical in b_t, plus target NLL on unchanged-target rows 0..2 using a fixed-rotation stand-in!
    art1_mut = [np.array([1, 2, 3, 4, 5, 55, 56], dtype=np.int32), np.array([31, 32, 33, 34, 35], dtype=np.int32)]
    _, p1_m, c_m, t_m, B_mut = rollout_causal_semantic_base([art1_mut, art2], U_sem, sif_w, decay_lambda=0.95)
    assert float(np.max(np.abs(B_a[:4] - B_mut[:4]))) == 0.0, "Future mutation leaked into earlier b_t!"
    assert float(np.max(np.abs(B_a[4] - B_mut[4]))) > 1e-4, "Perturbation at t=5 should affect step t=5"

    # Also verify exact bitwise equality of target NLL on unchanged-target rows 0..2 via fixed-rotation fiber stand-in
    R_op = np.linalg.qr(rng.standard_normal((d, d)))[0].astype(np.float32)
    F_a = U_sem[p1_a[:4]] @ R_op
    F_m = U_sem[p1_m[:4]] @ R_op
    assert float(np.max(np.abs(F_a - F_m))) == 0.0, "Future mutation leaked into earlier f_t!"
    P_unif = np.full((4, V), 1.0 / float(V), dtype=np.float64)
    W_in = U.astype(np.float64)
    sc_a = score_gibbs_fiber_bundle_cpu64(P_unif, t_a[:4], W_in, B_sem=B_a[:4], F_fib=F_a, beta_base=4.0, beta_fib=2.0)
    sc_m = score_gibbs_fiber_bundle_cpu64(P_unif, t_m[:4], W_in, B_sem=B_mut[:4], F_fib=F_m, beta_base=4.0, beta_fib=2.0)
    assert float(np.max(np.abs(sc_a["nll"][:3] - sc_m["nll"][:3]))) == 0.0, "Future mutation leaked into earlier hybrid NLL!"

    # Article-reset guarantee: art2 must be bit-exact identical regardless of art1!
    n_art1 = (len(art1[0]) - 2) + (len(art1[1]) - 2)
    assert float(np.max(np.abs(B_a[n_art1:] - B_mut[n_art1:]))) == 0.0, "Cross-article leakage detected!"


def test_exact_mkn3_and_mkn4_unit_normalization_and_gibbs_reduction() -> None:
    rng = np.random.default_rng(123)
    V = 40
    EOS = 39
    # Structured synthetic stream with rich n1/n2/n3/n4 count-of-counts
    chunks = []
    for _ in range(30):
        # Mix Zipfian local motifs and random transitions
        seq = rng.choice(np.arange(V - 1), size=150, p=np.exp(-0.12 * np.arange(V - 1)) / np.sum(np.exp(-0.12 * np.arange(V - 1))))
        chunks.append(seq.astype(np.int32))
        chunks.append(np.array([EOS], dtype=np.int32))
    train_toks = np.concatenate(chunks)

    # Evaluation sequence including seen and completely unseen contexts + t=1 (p2=-1)
    eval_p2 = np.array([-1, 0, 1, 2, 35, 36, 0, 1], dtype=np.int32)
    eval_p1 = np.array([0, 1, 2, 3, 36, 37, 0, 2], dtype=np.int32)
    eval_cur = np.array([1, 2, 3, 4, 37, 38, 1, 3], dtype=np.int32)
    eval_tgt = np.array([2, 3, 4, 5, 0, 1, 2, 4], dtype=np.int32)

    mkn3 = fit_mkn3_eval_tables(train_toks, eval_p1, eval_cur, vocab_size=V, eos_id=EOS)
    mkn4 = fit_mkn4_eval_tables(train_toks, eval_p2, eval_p1, eval_cur, vocab_size=V, eos_id=EOS)

    for d_val in mkn3.discounts_3 + mkn3.discounts_2 + mkn4.discounts_4:
        assert 0.0 <= d_val < 3.0

    P3, g3 = build_exact_mkn_prob_batch(mkn3, eval_cur, mkn3.ctx2_idx, dtype=np.float64)
    P4, g4 = build_exact_mkn_prob_batch(mkn3, eval_cur, mkn3.ctx2_idx, mkn4=mkn4, ctx3_batch=mkn4.ctx3_idx, dtype=np.float64)

    # Exact float64 normalization across ALL contexts (seen, unseen, block-start) to machine precision!
    assert float(np.max(np.abs(np.sum(P3, axis=1) - 1.0))) < 1e-14
    assert float(np.max(np.abs(np.sum(P4, axis=1) - 1.0))) < 1e-14
    assert np.all(P3 > 0.0) and np.all(P4 > 0.0)
    # At t=1 (p2 == -1), MKN4 reduces identically to MKN3
    assert float(np.max(np.abs(P4[0] - P3[0]))) == 0.0

    # Gibbs scoring reduces identically to -log P when beta=0, tau=1 and normalizes to 1e-14 when beta>0
    d = 12
    W_in = rng.standard_normal((V, d))
    W_in /= np.linalg.norm(W_in, axis=1, keepdims=True)
    B_sem = rng.standard_normal((len(eval_tgt), d))
    B_sem /= np.linalg.norm(B_sem, axis=1, keepdims=True)
    F_fib = rng.standard_normal((len(eval_tgt), d))
    F_fib /= np.linalg.norm(F_fib, axis=1, keepdims=True)

    sc0 = score_gibbs_fiber_bundle_cpu64(P3, eval_tgt, W_in, beta_base=0.0, beta_fib=0.0)
    direct_nll = -np.log(P3[np.arange(len(eval_tgt)), eval_tgt])
    assert float(np.max(np.abs(sc0["nll"] - direct_nll))) < 1e-12

    sc_fb = score_gibbs_fiber_bundle_cpu64(
        P4, eval_tgt, W_in, B_sem=B_sem, F_fib=F_fib, gate_fib=g4, tau_base=1.0, beta_base=3.0, beta_fib=2.0
    )
    assert sc_fb["max_gibbs_norm_err"] < 1e-14
    assert np.all(np.isfinite(sc_fb["nll"]))
    assert mkn_discounts_from_counts(np.array([1, 1, 2]))[0] > 0.0
