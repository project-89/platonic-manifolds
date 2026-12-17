"""Unit tests for M2D-L12 pure-physics ZeroNN (CC_dirJW, non-Abelian gauge, cat/dog order, zero-drift insertion)."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from experiments.molecular_2d_zeronn_true.build_atlas import (
    insert_article_boundaries,
    insert_living_clr_sparse_directed,
)
from experiments.molecular_2d_zeronn_true.run_benchmarks import (
    build_raw_l8_full_sentences,
    embed_batch_all_modes,
    sif_weights_from_freq,
)
from zero_nn.procrustes_gauge import fit_trigram_gauge_operators
from zero_nn.sparse_coherence_capital import (
    insert_online_sparse_directed_coherence_capital,
    solve_sparse_directed_coherence_capital,
)


def _make_synthetic_stream_and_atlas():
    # Synthetic mini-corpus with clear asymmetric grammar (V = 32 tokens).
    rng = np.random.default_rng(77)
    # Leave tokens V-4..V-1 completely absent so inactive-row exclusion in C_act is tested!
    V = 32
    V_active = V - 4
    # Build 2,000 structured sentences of length 10 so directed transitions & trigrams are rich.
    docs = []
    for _ in range(2000):
        # Structured pattern mixing subject/verb/object transitions
        s = rng.integers(0, V_active, size=10, dtype=np.int32)
        s[1] = (s[0] + 3) % V_active
        s[2] = (s[1] + 5) % V_active
        s[4] = (s[3] + 7) % V_active
        docs.append(s)
    tokens = np.concatenate(docs)
    ends = np.cumsum([len(d) for d in docs]).astype(np.int32)
    freq = np.bincount(tokens, minlength=V).astype(np.int64)

    # Directed co-occurrence matrix.
    rows, cols, vals = [], [], []
    for d in docs:
        for i in range(len(d)):
            for k in range(1, min(6, len(d) - i)):
                rows.append(int(d[i]))
                cols.append(int(d[i + k]))
                vals.append(1.0 / k)
    M_dir = sp.csr_matrix((vals, (rows, cols)), shape=(V, V), dtype=np.float64)

    _, bath = solve_sparse_directed_coherence_capital(
        M_dir, dim=16, p=0.5, steps=30, seed=42, degree_norm=False
    )
    assert bath.monotone_legal
    stream_b = insert_article_boundaries(tokens, ends)
    assert int(np.sum(stream_b == -1)) == len(docs)

    top_k = np.argsort(-freq)[:16]
    bf = fit_trigram_gauge_operators(
        stream_b, bath.U_out, bath.U_out, top_k, min_count=10, boundary_token_id=-1, reverse=False
    )
    bb = fit_trigram_gauge_operators(
        stream_b, bath.W_in, bath.W_in, top_k, min_count=10, boundary_token_id=-1, reverse=True
    )
    assert bf.max_orth_err_procrustes < 1e-11
    assert bb.max_orth_err_procrustes < 1e-11
    assert bf.max_commutator_abelian_top32 < 1e-11

    atlas = {
        "Z_concat": bath.Z_concat,
        "U_out": bath.U_out,
        "W_in": bath.W_in,
        "C_jw": bath.C_jw,
        "has_out": bath.has_out,
        "has_in": bath.has_in,
        "freq": freq,
        "gamma_self": np.array(bath.gamma_self),
        "n_eff": np.array(bath.n_eff),
        "tok_to_slot": bf.tok_to_slot,
        "R_fwd_proc": bf.R_procrustes,
        "R_bwd_proc": bb.R_procrustes,
        "R_fwd_ab": bf.R_abelian,
        "R_bwd_ab": bb.R_abelian,
        "R_fwd_perm": bf.R_permuted,
        "R_bwd_perm": bb.R_permuted,
    }
    return atlas, bath, M_dir, freq


def test_cat_dog_order_sensitivity_breaks_bow_commutativity():
    atlas, _, _, freq = _make_synthetic_stream_and_atlas()
    w_sif = sif_weights_from_freq(freq, a=1e-4)
    # "the(0) cat(1) chased(2) the(0) dog(3)" vs "the(0) dog(3) chased(2) the(0) cat(1)"
    seqs = [[0, 1, 2, 0, 3], [0, 3, 2, 0, 1]]
    modes = [
        "cc_dirjw_sif",
        "cc_dirjw_frozen_bath",
        "cc_dirjw_ordered_uv",
        "cc_dirjw_ordered_causal",
        "cc_procrustes_gauge_relax",
        "cc_fiber_bundle",
    ]
    emb, diag = embed_batch_all_modes(seqs, atlas, w_sif, modes)
    assert diag["n_active_rows"] == 28, f"Expected 28 active rows (4 inactive excluded), got {diag['n_active_rows']}"
    assert abs(diag["C_act_trace"] - 1.0) < 1e-6
    assert diag["cc_dirjw_frozen_bath"]["mean_l2_disp_from_sif"] > 1e-6
    assert diag["cc_procrustes_gauge_relax"]["n_energy_increases"] == 0
    # BOW modes must tie identically (cos == 1.0).
    assert abs(float(np.dot(emb["cc_dirjw_sif"][0], emb["cc_dirjw_sif"][1])) - 1.0) < 1e-12
    assert abs(float(np.dot(emb["cc_dirjw_frozen_bath"][0], emb["cc_dirjw_frozen_bath"][1])) - 1.0) < 1e-12
    # Every order-sensitive ZeroNN mode must strictly break commutativity (cos < 0.9999).
    for m in ("cc_dirjw_ordered_uv", "cc_dirjw_ordered_causal", "cc_procrustes_gauge_relax", "cc_fiber_bundle"):
        cos = float(np.dot(emb[m][0], emb[m][1]))
        assert cos < 0.9999, f"{m} failed to distinguish swapped word order (cos={cos})"


def test_cc_dirjw_scale_invariance_and_living_clr_zero_anchor_drift():
    _, bath1, M_dir, _ = _make_synthetic_stream_and_atlas()
    _, bath2 = solve_sparse_directed_coherence_capital(
        M_dir * 1e4, dim=16, p=0.5, steps=30, seed=42, degree_norm=False
    )
    assert np.allclose(bath1.Z_concat, bath2.Z_concat, atol=1e-4)
    # Frozen-coupling insertion AND living CLR insertion both leave bath untouched (0.0 anchor drift),
    # while living CLR exhibits strictly nonzero edge motion (dK/dt != 0).
    U_before = bath1.U_out.copy()
    z_q, _, _ = insert_online_sparse_directed_coherence_capital(M_dir[:3], M_dir.T.tocsr()[:3], bath1, query_steps=15)
    z_clr, rel_motion = insert_living_clr_sparse_directed(M_dir[:3], M_dir.T.tocsr()[:3], bath1, top_k=10, clr_steps=8)
    assert np.array_equal(bath1.U_out, U_before)
    assert np.allclose(np.linalg.norm(z_q, axis=1), 1.0, atol=1e-6)
    assert np.allclose(np.linalg.norm(z_clr, axis=1), 1.0, atol=1e-6)
    assert rel_motion > 1e-3, f"Living CLR edge motion unexpectedly tiny: {rel_motion}"


def test_raw_l8_sentences_exact_word_multiset():
    sents, idx_map = build_raw_l8_full_sentences()
    assert len(sents) == 12
    for g, ix in idx_map.items():
        bag = sorted(sents[ix[0]].split())
        for j in ix[1:]:
            assert sorted(sents[j].split()) == bag
