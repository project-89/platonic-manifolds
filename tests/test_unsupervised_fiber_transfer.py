"""Fast CPU unit tests for zero_nn.unsupervised_fiber_transfer (Wave 17-B / EXP-NEXT-13, v0.8.0)."""

from __future__ import annotations

import numpy as np

from zero_nn.trace_manifold_transfer import _polar_orth_canonical
from zero_nn.unsupervised_fiber_transfer import (
    discover_unsupervised_transition_fiber,
    filter_transitions_by_self_consistency,
    fit_self_consistent_precision_weights,
    select_precision_weighted_fisher_subset,
)


def test_wave17b_thm1_precision_weighted_fisher_beats_unweighted_under_noise_trap() -> None:
    rng = np.random.default_rng(1701)
    # High-spread noisy sector (40 prompts, low precision tau=0.05) vs lower-spread clean sector (40 prompts, tau=1.0)
    X_noisy = rng.standard_normal((40, 12))
    X_noisy /= np.linalg.norm(X_noisy, axis=1, keepdims=True)
    X_clean = np.zeros((40, 12))
    X_clean[:, :6] = rng.standard_normal((40, 6))
    X_clean /= np.linalg.norm(X_clean, axis=1, keepdims=True)
    X = np.vstack([X_noisy, X_clean])
    tau = np.array([0.05] * 40 + [1.0] * 40, dtype=np.float64)

    res_prec = select_precision_weighted_fisher_subset(X, tau, budget_k=16, eps_reg=0.1)
    res_unw = select_precision_weighted_fisher_subset(X, np.ones(80), budget_k=16, eps_reg=0.1)

    # Exact Matrix Determinant Lemma telescoping
    assert res_prec["mdl_telescoping_err"] < 1e-12
    assert res_unw["mdl_telescoping_err"] < 1e-12

    # Compute true Fisher logdet of unweighted selection under true tau
    Xu = X[res_unw["selected_indices"]]
    tu = tau[res_unw["selected_indices"]]
    _, unw_true_fisher = np.linalg.slogdet(np.eye(12) + 10.0 * (Xu.T * tu[None, :]) @ Xu)
    assert res_prec["fisher_logdet"] > float(unw_true_fisher) + 2.0
    # Unweighted wastes budget on high-spread noisy sector; precision-weighted prioritizes clean sector!
    assert int(np.sum(res_prec["selected_indices"] >= 40)) > int(np.sum(res_unw["selected_indices"] >= 40))

    # Verify fixed_prefix_indices stays strictly inside budget_k with zero duplicates
    res_pref = select_precision_weighted_fisher_subset(X, tau, budget_k=16, eps_reg=0.1, fixed_prefix_indices=[0, 1, 40, 41])
    assert len(res_pref["selected_indices"]) == 16
    assert len(set(res_pref["selected_indices"].tolist())) == 16
    assert set(res_pref["selected_indices"][:4].tolist()) == {0, 1, 40, 41}
    assert res_pref["mdl_telescoping_err"] < 1e-12


def test_wave17b_thm2_self_consistency_purity_and_disagreement_split() -> None:
    rng = np.random.default_rng(1702)
    # 6 states, q = 0.65 > r = 0.07 -> agreement must strictly amplify purity and disagreements must be error-enriched!
    probs = np.array([0.65, 0.07, 0.07, 0.07, 0.07, 0.07])
    draws_all = []
    for _ in range(1000):
        ys = rng.choice(6, size=3, p=probs)
        draws_all.append([(0, int(y)) for y in ys])

    res = filter_transitions_by_self_consistency(draws_all, min_agree=2)
    agree_acc = float(np.mean([dst == 0 for _, dst in res["agree_transitions"]]))
    disagree_err = float(np.mean([dst != 0 for _, dst in res["disagree_transitions"]]))
    assert agree_acc > 0.90  # amplified from 0.65 -> ~0.95+!
    assert disagree_err > 0.70  # error-enriched well above 0.35 raw error rate!

    # Verify verifier-free precision estimator ranks high-agreement sector strictly above low-agreement sector
    pw = fit_self_consistent_precision_weights(
        warm_sector_ids=[0] * 20 + [1] * 20,
        warm_agreement_scores=[0.3] * 20 + [0.95] * 20,
        n_sectors=2,
    )
    assert pw["sector_taus"][1] > pw["sector_taus"][0] * 3.0


def test_wave17b_thm3_and_thm4_unsupervised_d4_fiber_discovery_and_denoising() -> None:
    # Dihedral group D4 on 8 anonymous opaque symbol strings (ZERO hand-built geometry!)
    syms = [f"sym_{i}" for i in range(8)]
    d4_ops = {
        "cw": lambda i: 2 * (((i // 2) + 1) % 4) + (i % 2),
        "ccw": lambda i: 2 * (((i // 2) - 1) % 4) + (i % 2),
        "fliph": lambda i: 2 * ({0: 0, 2: 2, 1: 3, 3: 1}[i // 2]) + (1 - (i % 2)),
        "flipv": lambda i: 2 * ({1: 1, 3: 3, 0: 2, 2: 0}[i // 2]) + (1 - (i % 2)),
    }
    rng = np.random.default_rng(1703)
    all_obs = []
    by_op = {k: [] for k in d4_ops}
    for _ in range(100):
        for op, fn in d4_ops.items():
            x = int(rng.integers(0, 8))
            # 25% corrupted transitions!
            y = fn(x) if rng.random() > 0.25 else int(rng.integers(0, 8))
            all_obs.append((syms[x], syms[y]))
            by_op[op].append((x, y))

    disc = discover_unsupervised_transition_fiber(all_obs, syms, dim=16, p=1.0, n_steps=80, seed=13001)
    assert disc["monotone_legal"]
    Z = disc["Z_fiber"]
    assert Z.shape == (8, 16)

    Rs = {op: _polar_orth_canonical(Z[[x for x, _ in by_op[op]]].T @ Z[[y for _, y in by_op[op]]]) for op in d4_ops}
    # Non-Abelian commutator strictly positive (cw and fliph do not commute in D4!)
    assert float(np.linalg.norm(Rs["cw"] @ Rs["fliph"] - Rs["fliph"] @ Rs["cw"], ord="fro")) > 1.0

    # 4-step rollout accuracy on unsupervised noisy-discovered fiber must be 100% (Wave 17-B Thms 3 & 4!)
    op_names = list(d4_ops.keys())
    hits = 0
    for _ in range(100):
        x = int(rng.integers(0, 8))
        seq = [op_names[int(j)] for j in rng.integers(0, 4, size=4)]
        cur = x
        for op in seq:
            cur = d4_ops[op](cur)
        z = Z[x].copy()
        for op in seq:
            z = z @ Rs[op]
            z /= max(float(np.linalg.norm(z)), 1e-12)
        hits += int(int(np.argmax(Z @ z)) == cur)
    assert hits == 100
