"""Fast CPU unit tests for M2D-L14 zero-mean differential molecular steering."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from experiments.molecular_2d_zero_mean_steering import analyze, prepare, run_gpu


def test_forbidden_word_boundary_regex():
    # "separated" contains substring "para" and MUST pass word-boundary check
    prepare.verify_unfamiliar_text(" carbons separated by one ring carbon.", "ok_sep")
    for bad in ("the ortho sites", "META position", "para carbon", "1,2-disubstituted", "1,4 ring"):
        with pytest.raises(ValueError):
            prepare.verify_unfamiliar_text(bad, "bad")


def test_build_texts_payload_matches_locked_l9():
    l9_path = prepare.ROOT / "experiments/molecular_2d_wording/prompts.json"
    l9 = json.loads(l9_path.read_bytes())
    payload = prepare.build_texts_payload(l9)
    assert len(payload["format_a"]["calibration_prompts"]) == 3
    assert len(payload["format_b"]["calibration_prompts"]) == 3
    assert sum(len(v) for v in payload["format_a"]["continuations"].values()) == 9
    assert sum(len(v) for v in payload["format_b"]["continuations"].values()) == 30
    assert payload["format_b"]["primary_sets"] == ["a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4"]


def test_pca_plane_3_orthonormal_and_centered():
    rng = np.random.default_rng(7)
    h3 = rng.normal(size=(3, 64))
    y_f3, mu, basis, rad = run_gpu.pca_plane_3(h3)
    assert y_f3.shape == (3, 2)
    assert basis.shape == (64, 2)
    np.testing.assert_allclose(basis.T @ basis, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(y_f3.mean(axis=0), 0.0, atol=1e-12)
    # Exact reconstruction of centered states
    recon = mu[None, :] + y_f3 @ basis.T
    np.testing.assert_allclose(recon, h3, atol=1e-12)
    assert rad > 0.0


def test_fit_pair_diff_direction_unit_linear_and_zero_norm():
    rng = np.random.default_rng(11)
    y_f3 = np.array([[1.0, 0.0], [-0.5, np.sqrt(3) / 2], [-0.5, -np.sqrt(3) / 2]])
    l8_g = np.repeat(np.arange(3, dtype=np.int32), 60)
    # Construct synthetic molecular vectors with strong site signal + scaffold noise
    scaff = rng.normal(size=(180, 16))
    site_sig = rng.normal(size=(3, 16))
    xp = np.empty((180, 2, 16))
    for i, g in enumerate(l8_g):
        a, b = run_gpu.SITES[g]
        xp[i, 0] = scaff[i] + 2.0 * site_sig[a]
        xp[i, 1] = scaff[i] + 2.0 * site_sig[b]
    mu_m = xp.reshape(-1, 16).mean(axis=0)
    q = np.vstack([site_sig[0], site_sig[1], site_sig[2]]) + mu_m[None, :]

    u_unit = run_gpu.fit_pair_diff_direction(xp.reshape(-1, 16), l8_g, y_f3, mu_m, q, mode="unit")
    np.testing.assert_allclose(np.linalg.norm(u_unit, axis=1), 1.0, atol=1e-12)
    # Diagonal cosine with true y_f3 should dominate
    cos_mat = u_unit @ run_gpu.unit(y_f3).T
    assert np.all(np.argmax(cos_mat, axis=1) == np.arange(3))

    # Linear mode preserves amplitude and has positive calibration scaling
    u_lin = run_gpu.fit_pair_diff_direction(xp.reshape(-1, 16), l8_g, y_f3, mu_m, q, mode="linear")
    assert u_lin.shape == (3, 2) and np.all(np.isfinite(u_lin))

    # Exact zero-difference desc_15d behavior
    q_zero = np.vstack([mu_m, mu_m])
    with pytest.raises(ValueError):
        run_gpu.fit_pair_diff_direction(xp.reshape(-1, 16), l8_g, y_f3, mu_m, q_zero, allow_zero_norm=False)
    u_zero = run_gpu.fit_pair_diff_direction(xp.reshape(-1, 16), l8_g, y_f3, mu_m, q_zero, allow_zero_norm=True)
    np.testing.assert_allclose(u_zero, 0.0)


def test_make_delta_vec_swap_inverts_contrast():
    rng = np.random.default_rng(19)
    y_f3 = np.array([[1.0, 0.0], [-0.5, np.sqrt(3) / 2], [-0.5, -np.sqrt(3) / 2]])
    basis = np.eye(8, 2)
    l8_g = np.repeat(np.arange(3, dtype=np.int32), 40)
    l9_g = np.repeat(np.arange(3, dtype=np.int32), 10)
    site_sig = np.eye(3, 6)
    xp = np.empty((120, 2, 6))
    for i, g in enumerate(l8_g):
        a, b = run_gpu.SITES[g]
        xp[i, 0] = site_sig[a] + 0.05 * rng.normal(size=6)
        xp[i, 1] = site_sig[b] + 0.05 * rng.normal(size=6)
    mu_m = site_sig.mean(axis=0)
    q = np.empty((30, 2, 6))
    for i, g in enumerate(l9_g):
        a, b = run_gpu.SITES[g]
        q[i, 0] = site_sig[a]
        q[i, 1] = site_sig[b]
    views = {"topo_live": (xp.reshape(-1, 6), mu_m, q.reshape(-1, 6), False)}
    d_live = run_gpu.make_delta_vec(views, "topo_live", l8_g, l9_g, y_f3, basis, rad=2.0, swap=False).reshape(30, 2, 8)
    d_swap = run_gpu.make_delta_vec(views, "topo_live", l8_g, l9_g, y_f3, basis, rad=2.0, swap=True).reshape(30, 2, 8)
    # Swapping a<->b must flip the pair difference direction (dot product strongly negative)
    dots = np.sum((d_live[:, 0] - d_live[:, 1]) * (d_swap[:, 0] - d_swap[:, 1]), axis=1)
    assert np.all(dots < -3.0)


def test_scoring_same_choice_and_gate_strictness():
    l9_g = np.repeat(np.arange(3, dtype=np.int32), 300)
    l9_cell = np.repeat(np.arange(9, dtype=np.int32), 100)
    boot_idx = analyze.stratified_boot_weights(l9_cell, n_boot=500, seed=42)

    # Constant offset causes 100% same_choice & 50% ind, yet 100% paired if tiny signal present!
    unp = np.array([-1.0, -2.0, -3.0])
    mu_bias = np.array([-0.20, -0.40, 0.00])
    lp_rep = np.zeros((900, 2, 3))
    for i, g in enumerate(l9_g):
        a, b = run_gpu.SITES[g]
        lp_rep[i, 0] = unp + mu_bias
        lp_rep[i, 1] = unp + mu_bias
        lp_rep[i, 0, a] += 0.02
        lp_rep[i, 1, b] += 0.02
    ind_p, ass_p, same_p = analyze.score_triplets_per_pair(lp_rep.reshape(1800, 3), unp, [(0, 3)], l9_g)
    assert np.isclose(ind_p.mean(), 0.5)
    assert np.isclose(ass_p.mean(), 1.0)
    assert np.isclose(same_p.mean(), 1.0)

    # Subtracting mu_origin (unp + mu_bias) rescues ind -> 1.0 and drops same_choice -> 0.0!
    ind_mu, ass_mu, same_mu = analyze.score_triplets_per_pair(lp_rep.reshape(1800, 3), unp + mu_bias, [(0, 3)], l9_g)
    assert np.isclose(ind_mu.mean(), 1.0)
    assert np.isclose(ass_mu.mean(), 1.0)
    assert np.isclose(same_mu.mean(), 0.0)

    # Gate fails if even ONE condition fails (e.g. one contrast <= 50%)
    good_ind = np.full(900, 0.70)
    good_ass = np.full(900, 0.80)
    good_same = np.full(900, 0.40)
    bad_swap = (np.full(900, 0.30), np.full(900, 0.25), np.full(900, 0.40))
    chance = (np.full(900, 0.50), np.full(900, 0.50), np.full(900, 0.50))
    rep_fail = (np.full(900, 0.50), np.full(900, 0.70), np.full(900, 0.95))

    res_pass = analyze.evaluate_gate(
        live_pair=(good_ind, good_ass, good_same),
        swap_pair=bad_swap,
        shuf_pairs=[chance, chance, chance, chance],
        desc_pair=chance,
        replace_pair=rep_fail,
        l9_group=l9_g,
        boot_idx=boot_idx,
        ind_lb_thresh=0.52,
        ass_lb_thresh=0.55,
        swap_ind_max=0.48,
        swap_ass_max=0.45,
        live_minus_swap_lb=0.05,
        replace_gain_lb=0.02,
    )
    assert res_pass["pass"] is True

    # Break just one contrast (2-3 -> 0.49) -> gate MUST fail!
    one_bad = good_ind.copy()
    one_bad[l9_g == 0] = 0.49
    res_fail = analyze.evaluate_gate(
        live_pair=(one_bad, good_ass, good_same),
        swap_pair=bad_swap,
        shuf_pairs=[chance, chance, chance, chance],
        desc_pair=chance,
        replace_pair=rep_fail,
        l9_group=l9_g,
        boot_idx=boot_idx,
        ind_lb_thresh=0.52,
        ass_lb_thresh=0.55,
        swap_ind_max=0.48,
        swap_ass_max=0.45,
        live_minus_swap_lb=0.05,
        replace_gain_lb=0.02,
    )
    assert res_fail["pass"] is False
    assert res_fail["checks"]["all_contrasts_gt_50"] is False


def test_bonferroni_ci_wider_than_nominal():
    rng = np.random.default_rng(123)
    draws = rng.normal(size=5000)
    lo95, hi95 = analyze.ci_from_draws(draws, alpha=0.05)
    lo_b, hi_b = analyze.ci_from_draws(draws, alpha=0.05 / 3.0)
    assert lo_b < lo95 and hi_b > hi95


def test_end_to_end_synthetic_analyze_contract(tmp_path: Path):
    """Verify full run_gpu -> analyze.py key contract, JSON serialization, and deterministic replay."""
    rng = np.random.default_rng(2026)
    l9_group = np.repeat(np.arange(3, dtype=np.int32), 300)
    l9_cell = np.repeat(np.arange(9, dtype=np.int32), 100)
    mol_path = tmp_path / "molecular.npz"
    np.savez(mol_path, l9_group=l9_group, l9_cell=l9_cell)

    cut14_arms = [
        "topo_live__add", "topo_static_full__add", "topo_live__add_swap",
        "topo_live__add_shuffle_0", "topo_live__add_shuffle_1", "topo_live__add_shuffle_2", "topo_live__add_shuffle_3",
        "morgan_live__add", "morgan_live__add_swap", "desc_15d__add",
        "topo_live__add_alpha2", "topo_live__add_linear", "morgan_static_full__add",
        "morgan_live__add_shuffle_0", "morgan_live__add_shuffle_1", "morgan_live__add_shuffle_2", "morgan_live__add_shuffle_3",
        "topo_live__replace", "topo_live__replace_swap",
        "topo_live__replace_shuffle_0", "topo_live__replace_shuffle_1", "topo_live__replace_shuffle_2", "topo_live__replace_shuffle_3",
        "morgan_live__replace", "morgan_live__replace_swap", "desc_15d__replace",
    ]
    sec_arms = [
        "topo_live__add", "topo_static_full__add", "topo_live__add_swap",
        "topo_live__add_shuffle_0", "topo_live__add_shuffle_1",
        "morgan_live__add", "morgan_live__add_swap", "desc_15d__add",
    ]
    assert len(cut14_arms) == 26 and len(sec_arms) == 8

    arrs = {}
    formats_meta = {}
    for fmt_name, set_names in (
        ("format_b", ["a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4", "example", "familiar"]),
        ("format_a", ["unfamiliar_primary", "unfamiliar_alt", "familiar_control"]),
    ):
        n_c = 3 * len(set_names)
        slices = {s: [3 * i, 3 * (i + 1)] for i, s in enumerate(set_names)}
        arrs[f"{fmt_name}__unpatched_mean_lp"] = rng.normal(-2.0, 0.2, size=n_c).astype(np.float32)
        arrs[f"{fmt_name}__unpatched_sum_lp"] = rng.normal(-10.0, 1.0, size=n_c).astype(np.float32)
        sites = {}
        for sk in ("cut14", "cut18", "cut21", "ml_14_20"):
            arms = cut14_arms if sk == "cut14" else sec_arms
            if sk != "ml_14_20":
                arrs[f"{fmt_name}__{sk}__mu_origin_mean_lp"] = rng.normal(-2.1, 0.2, size=n_c).astype(np.float32)
                arrs[f"{fmt_name}__{sk}__mu_origin_sum_lp"] = rng.normal(-10.5, 1.0, size=n_c).astype(np.float32)
                arrs[f"{fmt_name}__{sk}__oracle_replace_unit_mean_lp"] = rng.normal(-2.1, 0.2, size=(3, n_c)).astype(np.float32)
                arrs[f"{fmt_name}__{sk}__oracle_replace_unit_sum_lp"] = rng.normal(-10.5, 1.0, size=(3, n_c)).astype(np.float32)
            arrs[f"{fmt_name}__{sk}__oracle_add_exact_mean_lp"] = rng.normal(-2.0, 0.2, size=(3, n_c)).astype(np.float32)
            arrs[f"{fmt_name}__{sk}__oracle_add_exact_sum_lp"] = rng.normal(-10.0, 1.0, size=(3, n_c)).astype(np.float32)
            arrs[f"{fmt_name}__{sk}__oracle_replace_exact_mean_lp"] = rng.normal(-2.1, 0.2, size=(3, n_c)).astype(np.float32)
            arrs[f"{fmt_name}__{sk}__oracle_replace_exact_sum_lp"] = rng.normal(-10.5, 1.0, size=(3, n_c)).astype(np.float32)
            arrs[f"{fmt_name}__{sk}__oracle_add_unit_dose_mean_lp"] = rng.normal(-2.0, 0.2, size=(4, 3, n_c)).astype(np.float32)
            arrs[f"{fmt_name}__{sk}__oracle_add_unit_dose_sum_lp"] = rng.normal(-10.0, 1.0, size=(4, 3, n_c)).astype(np.float32)
            arrs[f"{fmt_name}__{sk}__mean_lp"] = rng.normal(-2.0, 0.2, size=(len(arms), 1800, n_c)).astype(np.float32)
            arrs[f"{fmt_name}__{sk}__sum_lp"] = rng.normal(-10.0, 1.0, size=(len(arms), 1800, n_c)).astype(np.float32)
            sites[sk] = {
                "layers": [14, 16, 18, 20] if sk == "ml_14_20" else [int(sk[3:])],
                "oracle_alphas": [0.5, 1.0, 2.0, 4.0],
                "arms": arms,
            }
        formats_meta[fmt_name] = {
            "set_order": set_names,
            "set_slices": slices,
            "continuations": ["x"] * n_c,
            "parity": {},
            "layer_geom": {},
            "sites": sites,
        }

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    np.savez(raw_dir / "part_s_steer.npz", **arrs)
    meta = {
        "experiment": "M2D-L14",
        "tier": "PRELIMINARY / EXPLORATORY",
        "repo": "Qwen/Qwen2.5-7B",
        "revision": "abc",
        "execution_commit": "def",
        "run_gpu_sha256": "000",
        "bundle_lock": {},
        "elapsed_s": 1.0,
        "formats": formats_meta,
    }
    (raw_dir / "run_meta.json").write_text(json.dumps(meta))

    s1 = analyze.analyze_run(raw_dir, mol_path, n_boot=250)
    s2 = analyze.analyze_run(raw_dir, mol_path, n_boot=250)
    b1 = json.dumps(s1, sort_keys=True, allow_nan=False)
    b2 = json.dumps(s2, sort_keys=True, allow_nan=False)
    assert b1 == b2
    assert len(s1["gates"]) == 9
    assert all(g["pass"] is False for g in s1["gates"].values())

    # Verify molecular digest check catches mismatched bundle
    meta["bundle_lock"] = {"molecular_sha256": "0" * 64}
    (raw_dir / "run_meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        analyze.analyze_run(raw_dir, mol_path, n_boot=250)


def test_historical_continuity_constants_and_tile_divisor():
    # Exact M2D-L13 ridge regularization and exact tile divisor of 1,800 L9 queries
    assert run_gpu.LAM_DIFF == 0.05
    assert 1800 % run_gpu.DEFAULT_BATCH_SIZE == 0
    # Verify protocol cites the pinned M2D-L13 Qwen2.5-7B revision
    proto = (prepare.HERE / "PROTOCOL.md").read_text()
    assert "d149729398750b98c0af14eb82c78cfe92750796" in proto
    assert "a09a35458c702b33eeacc393d103063234e8bc28" not in proto

