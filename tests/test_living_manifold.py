"""Fast CPU invariant & unit tests for `zero_nn.living_manifold`."""

from __future__ import annotations

import pathlib
import warnings

import numpy as np
import pytest

from zero_nn.living_manifold import (
    BatchIngestResult,
    IngestRecord,
    LivingPlatonicManifold,
    RatioMarginResult,
    SubsetSelectionResult,
    ratio_margin_score,
    scale_invariant_sep_ratio,
    select_max_surprise_subset,
)
from zero_nn.nematic_lohe import build_sym_knn_coupling, row_l2_normalize


def _synthetic_cluster_coupling(
    n_tr: int = 72,
    n_te: int = 24,
    k_cls: int = 4,
    ambient_dim: int = 16,
    seed: int = 11,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = row_l2_normalize(rng.standard_normal((k_cls, ambient_dim)))
    labels = np.arange(n_tr + n_te) % k_cls
    X = row_l2_normalize(centers[labels] + 0.30 * rng.standard_normal((n_tr + n_te, ambient_dim)))
    D2 = np.sum((X[:, None, :] - X[:n_tr][None, :, :]) ** 2, axis=2)
    K_at = np.exp(-D2 / 0.5)
    return build_sym_knn_coupling(K_at, n_train=n_tr, knn_k=15)


def test_zero_anchor_drift_and_zero_inter_query_drift_all_modes():
    Kt_tt, Kt_at = _synthetic_cluster_coupling(n_tr=72, n_te=20, seed=17)
    K_queries = Kt_at[72:]
    K_queries_pert = K_queries.copy()
    K_queries_pert[0] = np.roll(K_queries_pert[0], 7) * 0.4

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        eng = LivingPlatonicManifold(dim=20, geometry="tikhonov_resolvent", eps0=1.0, delta=0.5, eta=0.05)
        eng.fit_anchors(Kt_tt)
    anc_before = eng.Z_anchors.copy()

    # Read-only immutability on Z_anchors, P_op, and P_init
    with pytest.raises(ValueError):
        eng.Z_anchors[0, 0] = 999.0
    assert eng.P_op is not None
    with pytest.raises(ValueError):
        eng.P_op[0, 0] = 999.0
    with pytest.raises(ValueError):
        eng.P_init[0, 0] = 999.0

    for mode in ("frozen_resolvent", "frozen_burg_ode", "frozen_nematic_ode"):
        eng.reset_surprise_state()
        res_ref = eng.ingest_batch(K_queries, mode=mode, update_surprise_state=True)
        assert isinstance(res_ref, BatchIngestResult)
        assert float(np.max(np.abs(eng.Z_anchors - anc_before))) == 0.0

        eng.reset_surprise_state()
        res_pert = eng.ingest_batch(K_queries_pert, mode=mode, update_surprise_state=False)
        assert float(np.max(np.abs(eng.Z_anchors - anc_before))) == 0.0
        # Exact 0.0 batch-composition inter-query drift: perturbing row 0 never alters rows 1..B-1
        assert float(np.max(np.abs(res_ref.embeddings[1:] - res_pert.embeddings[1:]))) == 0.0
        assert float(np.max(np.abs(res_ref.embeddings[0] - res_pert.embeddings[0]))) > 1e-3

        # Isolated zero query row maps cleanly to zero vector with 0.0 surprise and is_isolated=True
        rec_iso = eng.ingest(np.zeros(72), mode=mode, update_surprise_state=False)
        assert isinstance(rec_iso, IngestRecord)
        assert rec_iso.is_isolated is True
        assert float(np.linalg.norm(rec_iso.embedding)) == 0.0
        assert rec_iso.surprise == 0.0

    # All 4 anchor geometries fit cleanly and preserve zero anchor drift
    for geom, mode in (
        ("tikhonov_heat_kernel", "frozen_resolvent"),
        ("burg_logdet_lohe", "frozen_burg_ode"),
        ("nematic_lohe_auto", "frozen_nematic_ode"),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            e = LivingPlatonicManifold(dim=16, geometry=geom, train_steps=60, query_steps=30, seed=7)
            e.fit_anchors(Kt_tt)
        z0 = e.Z_anchors.copy()
        out = e.ingest_batch(K_queries[:6], mode=mode, update_surprise_state=True)
        assert out.embeddings.shape == (6, e.effective_dim)
        assert float(np.max(np.abs(e.Z_anchors - z0))) == 0.0

    # Non-spectral anchor geometry cleanly rejects frozen_resolvent mode
    e_burg = LivingPlatonicManifold(dim=16, geometry="burg_logdet_lohe", train_steps=40, seed=7)
    e_burg.fit_anchors(Kt_tt)
    with pytest.raises(ValueError, match="frozen_resolvent"):
        e_burg.ingest(K_queries[0], mode="frozen_resolvent")


def test_matrix_determinant_lemma_telescoping_and_inverse_fidelity_fp64():
    Kt_tt, Kt_at = _synthetic_cluster_coupling(n_tr=64, n_te=30, seed=23)
    K_queries = Kt_at[64:]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        eng = LivingPlatonicManifold(dim=24, geometry="tikhonov_resolvent", eps0=1.25, delta=0.5, eta=0.05)
        eng.fit_anchors(Kt_tt)

    # Read-only score_surprise must NOT mutate P_t
    P_before = eng.P_current.copy()
    z_probe = eng.ingest(K_queries[0], update_surprise_state=False).embedding
    _ = eng.score_surprise(z_probe)
    assert float(np.max(np.abs(eng.P_current - P_before))) == 0.0
    assert eng.n_stream_updates == 0

    # Stream first 15 one-by-one, then next 15 as batch
    embs = []
    gains = []
    for i in range(15):
        rec = eng.ingest(K_queries[i], mode="frozen_resolvent", update_surprise_state=True)
        assert rec.quadratic_form >= 0.0
        assert rec.surprise >= 0.0
        assert rec.state_updated is True
        assert rec.step_index == i + 1
        embs.append(rec.embedding)
        gains.append(rec.surprise)

    batch_res = eng.ingest_batch(K_queries[15:], mode="frozen_resolvent", update_surprise_state=True)
    embs_all = np.vstack([np.stack(embs, axis=0), batch_res.embeddings])
    gains_all = np.concatenate([np.array(gains), batch_res.surprises])

    inv = eng.verify_precision_invariants(embs_all)
    assert abs(float(np.sum(gains_all)) - eng.total_logdet_gain) < 1e-13
    assert inv["logdet_abs_error"] < 1e-12, f"Log-det telescoping error too large: {inv}"
    assert inv["inverse_fro_error"] < 1e-12, f"Inverse fidelity error too large: {inv}"

    # Reset restores P_0 bit-for-bit
    eng.reset_surprise_state()
    assert eng.n_stream_updates == 0
    assert eng.total_logdet_gain == 0.0
    assert float(np.max(np.abs(eng.P_current - eng.P_init))) == 0.0


def test_ood_novel_orthogonal_cluster_surprise_and_monotonic_adaptation():
    """Exercise LivingPlatonicManifold directly on 4 dense clusters + 1 rare orthogonal cluster."""
    # 4 dense clusters (20 anchors each) + 1 rare orthogonal cluster (2 anchors) -> 5 orthogonal blocks
    # Distinct sub-unit eigenvalues (< 0.999) ensure all 5 orthogonal cluster modes are retained!
    sizes = [20, 20, 20, 20, 2]
    block_evals = [0.95, 0.92, 0.89, 0.86, 0.83]
    n_anc = sum(sizes)
    K_anc = np.zeros((n_anc, n_anc), dtype=np.float64)
    offsets = np.cumsum([0] + sizes)
    for c in range(5):
        a, b = offsets[c], offsets[c + 1]
        K_anc[a:b, a:b] = block_evals[c] / float(sizes[c])

    eng = LivingPlatonicManifold(dim=5, geometry="tikhonov_resolvent", eps0=1.0, delta=0.5, eta=0.05)
    eng.fit_anchors(K_anc, already_normalized=True)
    assert eng.active_rank == 5

    # Query vector coupled cleanly to dense cluster 0 vs rare cluster 4
    k_dense = np.zeros(n_anc, dtype=np.float64)
    k_dense[offsets[0] : offsets[1]] = 1.0 / float(sizes[0])
    k_rare = np.zeros(n_anc, dtype=np.float64)
    k_rare[offsets[4] : offsets[5]] = 1.0 / float(sizes[4])

    s_dense_init = eng.ingest(k_dense, mode="frozen_resolvent", update_surprise_state=False).surprise
    z_rare = eng.ingest(k_rare, mode="frozen_resolvent", update_surprise_state=False).embedding
    s_rare_static = float(eng.score_surprise(z_rare, use_initial_precision=True))

    # Stream 6 repeat arrivals of the rare orthogonal cluster directly through eng.ingest()
    rare_stream_surprises = []
    for _ in range(6):
        rec = eng.ingest(k_rare, mode="frozen_resolvent", update_surprise_state=True)
        rare_stream_surprises.append(rec.surprise)

    # First arrival in rare orthogonal cluster must have strictly higher surprise than dense cluster
    assert rare_stream_surprises[0] > 3.0 * s_dense_init
    # Online Sherman-Morrison surprise must decay strictly monotonically across repeat arrivals
    for j in range(len(rare_stream_surprises) - 1):
        assert rare_stream_surprises[j] > rare_stream_surprises[j + 1], (
            f"Online Sherman-Morrison surprise did not decay monotonically: {rare_stream_surprises}"
        )
    # Read-only initial precision score stays unchanged while current precision drops
    assert abs(float(eng.score_surprise(z_rare, use_initial_precision=True)) - s_rare_static) < 1e-14
    assert float(eng.score_surprise(z_rare, use_initial_precision=False)) < rare_stream_surprises[-1]

    # Exact FP64 telescoping holds after streaming
    inv = eng.verify_precision_invariants(np.tile(z_rare, (6, 1)))
    assert inv["logdet_abs_error"] < 1e-12
    assert inv["inverse_fro_error"] < 1e-12


def test_select_max_surprise_subset_covers_orthogonal_clusters_and_edge_cases():
    rng = np.random.default_rng(2026)
    D = 12
    n_clusters = 6
    per_cluster = 12
    Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    dirs = Q[:, :n_clusters].T
    labels = np.repeat(np.arange(n_clusters), per_cluster)
    Z_pool = np.vstack(
        [row_l2_normalize(dirs[c][None, :] + 0.04 * rng.standard_normal((per_cluster, D))) for c in range(n_clusters)]
    )

    k = n_clusters
    eps0 = 0.25
    res = select_max_surprise_subset(Z_pool, k=k, eps0=eps0)
    assert isinstance(res, SubsetSelectionResult)
    assert res.indices.shape == (k,)
    assert len(set(res.indices.tolist())) == k

    # Must hit ALL 6 orthogonal clusters in 6 picks!
    covered = len(set(labels[res.indices].tolist()))
    assert covered == n_clusters, f"Expected full cluster coverage {n_clusters}, got {covered}"

    # Verify exact Matrix Determinant Lemma telescoping
    Z_sel = Z_pool[res.indices]
    _, ld_direct = np.linalg.slogdet(eps0 * np.eye(D) + Z_sel.T @ Z_sel)
    assert abs(res.final_logdet - float(ld_direct)) < 1e-12

    # Strictly higher log-det volume and coverage than random uniform subsets (average over 50 draws)
    rand_lds = []
    rand_covs = []
    for _ in range(50):
        idx = rng.choice(len(Z_pool), size=k, replace=False)
        _, ld_r = np.linalg.slogdet(eps0 * np.eye(D) + Z_pool[idx].T @ Z_pool[idx])
        rand_lds.append(float(ld_r))
        rand_covs.append(len(set(labels[idx].tolist())))
    assert res.final_logdet > float(np.mean(rand_lds)) + 1.0
    assert covered > float(np.mean(rand_covs))

    # Cross-check fast Loewner-contraction update against brute-force dense recomputation
    Z_nondeg = Z_pool * (1.0 + 0.01 * np.arange(len(Z_pool))[:, None] / float(len(Z_pool)))
    res_nd = select_max_surprise_subset(Z_nondeg, k=k, eps0=eps0)
    P_bf = np.eye(D) / eps0
    avail = np.ones(len(Z_nondeg), dtype=bool)
    bf_idx = []
    for _ in range(k):
        qs = np.array([Z_nondeg[i] @ P_bf @ Z_nondeg[i] if avail[i] else -np.inf for i in range(len(Z_nondeg))])
        i_star = int(np.argmax(qs))
        bf_idx.append(i_star)
        avail[i_star] = False
        u = P_bf @ Z_nondeg[i_star]
        P_bf = P_bf - np.outer(u, u) / (1.0 + float(Z_nondeg[i_star] @ u))
    assert res_nd.indices.tolist() == bf_idx
    _, ld_bf = np.linalg.slogdet(eps0 * np.eye(D) + Z_nondeg[bf_idx].T @ Z_nondeg[bf_idx])
    assert abs(res_nd.final_logdet - float(ld_bf)) < 1e-12

    # Non-empty Z_initial conditioning
    Z_init = Z_pool[:per_cluster]
    res_cond = select_max_surprise_subset(Z_pool[per_cluster:], k=n_clusters - 1, eps0=eps0, Z_initial=Z_init)
    covered_new = len(set(labels[per_cluster:][res_cond.indices].tolist()))
    assert covered_new == n_clusters - 1
    S_cond = eps0 * np.eye(D) + Z_init.T @ Z_init + Z_pool[per_cluster:][res_cond.indices].T @ Z_pool[per_cluster:][res_cond.indices]
    _, ld_cond = np.linalg.slogdet(S_cond)
    assert abs(res_cond.final_logdet - float(ld_cond)) < 1e-12

    # Edge cases: k=0, k=N, zero-vector pool, invalid float k & refresh_interval=0
    res_k0 = select_max_surprise_subset(Z_pool, k=0, eps0=eps0)
    assert res_k0.indices.shape == (0,) and res_k0.total_logdet_gain == 0.0
    assert abs(res_k0.final_logdet - D * np.log(eps0)) < 1e-12

    res_kN = select_max_surprise_subset(Z_pool[:10], k=10, eps0=eps0)
    assert sorted(res_kN.indices.tolist()) == list(range(10))
    _, ld_kN = np.linalg.slogdet(eps0 * np.eye(D) + Z_pool[:10].T @ Z_pool[:10])
    assert abs(res_kN.final_logdet - float(ld_kN)) < 1e-12

    res_zero = select_max_surprise_subset(np.zeros((5, D)), k=3, eps0=1.0)
    assert res_zero.indices.tolist() == [0, 1, 2]
    assert res_zero.total_logdet_gain == 0.0

    with pytest.raises(TypeError):
        select_max_surprise_subset(Z_pool, k=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        select_max_surprise_subset(Z_pool, k=3, refresh_interval=0)


def test_frozen_compass_exact_orthogonal_recovery_and_zero_drift():
    rng = np.random.default_rng(77)
    Kt_tt, Kt_at = _synthetic_cluster_coupling(n_tr=70, n_te=20, seed=31)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        eng = LivingPlatonicManifold(dim=16, geometry="tikhonov_resolvent", eps0=1.0, delta=0.5, eta=0.05)
        eng.fit_anchors(Kt_tt)

    D_eff = eng.effective_dim
    Q_rot, _ = np.linalg.qr(rng.standard_normal((D_eff, D_eff)))
    H_anc = eng.Z_anchors @ Q_rot

    chart = eng.attach_compass(H_anc, d_proj=D_eff)
    assert eng.has_compass
    assert float(np.max(np.abs(chart.R.T @ chart.R - np.eye(D_eff)))) < 1e-12
    R_before = chart.R.copy()
    Z_before = eng.Z_anchors.copy()

    batch = eng.ingest_batch(Kt_at[70:], mode="frozen_resolvent", update_surprise_state=True)
    assert batch.compass_projections is not None
    H_te_true = batch.embeddings @ Q_rot
    H_te_proj = eng.project_target_to_compass(H_te_true)
    mean_cos = float(np.mean(np.sum(batch.compass_projections * H_te_proj, axis=1)))
    assert mean_cos > 0.999999, f"Frozen compass recovery cosine too low: {mean_cos}"
    assert float(np.max(np.abs(eng.Z_anchors - Z_before))) == 0.0
    assert float(np.max(np.abs(eng.compass.R - R_before))) == 0.0

    sub_idx = eng.select_max_surprise_anchors(k=30).indices
    chart_sub = eng.attach_compass(H_anc[sub_idx], d_proj=D_eff, anchor_idx=sub_idx)
    H_te_sub = eng.project_target_to_compass(H_te_true)
    Z_te_sub = eng.project_to_compass(batch.embeddings)
    assert float(np.mean(np.sum(Z_te_sub * H_te_sub, axis=1))) > 0.999999
    assert chart_sub.R.shape == (D_eff, D_eff)


def test_ratio_margin_score_scale_invariance_ties_and_module17_witness():
    rng = np.random.default_rng(55)
    z = rng.standard_normal(12)
    centroids = rng.standard_normal((5, 12))
    radii = np.abs(rng.standard_normal(5)) + 0.1

    # Cosine ratio: invariant under independent extreme positive scalings c1 * z, c2 * centroids
    ref_cos = ratio_margin_score(z, centroids, metric="cosine")
    assert isinstance(ref_cos, RatioMarginResult)
    assert ref_cos.ratio >= 1.0
    for c1, c2 in ((1e-170, 1e170), (1e-4, 1e3), (0.37, 2.71), (1e200, 1e-200)):
        r = ratio_margin_score(c1 * z, c2 * centroids, metric="cosine")
        assert abs(r.ratio - ref_cos.ratio) < 1e-12
        assert r.top1_index == ref_cos.top1_index
        assert r.top2_index == ref_cos.top2_index

    # Exact cosine tie must return exact 1.0 (not 1 - 1e-12)
    tie_res = ratio_margin_score(np.array([1.0, 0.0]), np.array([[1.0, 1.0], [1.0, -1.0]]), metric="cosine")
    assert tie_res.ratio == 1.0

    # Distance ratio & Apollonius sepRatio: invariant under joint extreme positive scaling c > 0
    ref_dist = ratio_margin_score(z, centroids, metric="distance", class_radii=radii)
    assert ref_dist.apollonius_sep_ratio is not None
    assert ref_dist.apollonius_margin is not None
    for c in (1e-100, 1e-4, 0.37, 3.14, 1e100):
        r = ratio_margin_score(c * z, c * centroids, metric="distance", class_radii=c * radii)
        assert abs(r.ratio - ref_dist.ratio) < 1e-12
        assert r.apollonius_sep_ratio is not None
        assert abs(r.apollonius_sep_ratio - ref_dist.apollonius_sep_ratio) < 1e-12
        assert r.apollonius_margin is not None
        assert abs(r.apollonius_margin - c * ref_dist.apollonius_margin) < 1e-11 * max(1e-300, c * abs(ref_dist.apollonius_margin))

    # Distance d1 == 0 < d2 returns inf (strictly scale-invariant)
    r_exact_hit = ratio_margin_score(np.array([0.0, 0.0]), np.array([[0.0, 0.0], [1.0, 0.0]]), metric="distance")
    assert np.isinf(r_exact_hit.ratio)

    # Exact Lean Module 17 Theorem 1c(b) disjoint-ball witness
    C_w = np.array([[0.0, 0.0], [1.0, 0.0]])
    eta_w = np.array([0.1, 0.8])
    obs_w = np.array([0.35, 0.0])
    res_w = ratio_margin_score(obs_w, C_w, metric="distance", class_radii=eta_w)
    assert res_w.top1_index == 0
    assert abs(scale_invariant_sep_ratio(1.0, 0.1, 0.8) - (10.0 / 9.0)) < 1e-15
    assert res_w.apollonius_sep_ratio is not None and abs(res_w.apollonius_sep_ratio - 10.0 / 9.0) < 1e-15
    assert res_w.apollonius_margin is not None and abs(res_w.apollonius_margin - 0.4) < 1e-15


def test_guards_rank_deficiency_nan_validation_and_repo_hygiene():
    # Over-whitening guard (small eps0 / eta) vs spectral-concentration guard (small delta)
    with warnings.catch_warnings(record=True) as caught_ow:
        warnings.simplefilter("always")
        eng_ow = LivingPlatonicManifold(dim=16, geometry="tikhonov_resolvent", eps0=1e-5, delta=0.5, eta=0.05)
        assert any("IsotropySNRTradeoffLaws" in str(w.message) for w in caught_ow)
    with warnings.catch_warnings(record=True) as caught_conc:
        warnings.simplefilter("always")
        eng_conc = LivingPlatonicManifold(dim=16, geometry="tikhonov_resolvent", eps0=1.0, delta=1e-3, eta=0.05)
        assert any("spectral-concentration" in str(w.message) for w in caught_conc)

    # Rank-deficient spectral anchor atlas (zero-diagonal 4-mode graph -> negative trailing modes)
    rng = np.random.default_rng(9)
    X_low = row_l2_normalize(rng.standard_normal((24, 4)))
    K_low = X_low @ X_low.T - 0.1 * np.eye(24)  # at most 4 positive eigenvalues, 20 negative!
    with warnings.catch_warnings(record=True) as caught_rk:
        warnings.simplefilter("always")
        eng_rk = LivingPlatonicManifold(dim=10, geometry="tikhonov_resolvent", eps0=1.0, delta=0.5, eta=0.05)
        eng_rk.fit_anchors(K_low, already_normalized=True)
        assert any("Rank-deficient" in str(w.message) for w in caught_rk)
    assert eng_rk.effective_dim == 10
    assert eng_rk.active_rank <= 4
    assert eng_rk.diagnostics()["rank_warning"] is not None
    assert eng_ow._overwhitening_warning is not None
    assert eng_conc._concentration_warning is not None

    # NaN / inf / invalid scalar & array validation (must NEVER poison P_t!)
    with pytest.raises(ValueError):
        LivingPlatonicManifold(dim=16, delta=float("nan"))
    with pytest.raises(ValueError):
        LivingPlatonicManifold(dim=16, eps0=float("inf"))
    with pytest.raises(ValueError):
        LivingPlatonicManifold(dim=16, delta=0.0)
    with pytest.raises(ValueError):
        LivingPlatonicManifold(dim=16, eps0=-1.0)

    P_safe = eng_rk.P_current.copy()
    k_nan = np.zeros(24); k_nan[0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        eng_rk.ingest(k_nan, update_surprise_state=True)
    assert float(np.max(np.abs(eng_rk.P_current - P_safe))) == 0.0
    assert eng_rk.n_stream_updates == 0

    with pytest.raises(ValueError, match="NaN"):
        select_max_surprise_subset(np.array([[1.0, np.nan], [0.0, 1.0]]), k=1)
    with pytest.raises(ValueError, match="NaN"):
        ratio_margin_score(np.array([np.nan, 1.0]), np.array([[1.0, 0.0], [0.0, 1.0]]))

    # Zero local path leaks in our new public files
    repo = pathlib.Path(__file__).resolve().parents[1]
    needle = "/" + "Users/"
    for rel in ("zero_nn/living_manifold.py", "tests/test_living_manifold.py"):
        txt = (repo / rel).read_text(encoding="utf-8")
        assert needle not in txt, f"Local machine path leaked in {rel}"
