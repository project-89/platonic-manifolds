"""Comprehensive offline CPU unit & invariant tests for M2D-L21 (50K Universal Molecular Manifold)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_universal_manifold.analyze import (
    analyze_model,
    parse_broad_4trait_strict,
    parse_surgical_3trait_strict,
)
from experiments.molecular_2d_universal_manifold.prepare import (
    CELLS_16,
    recompute_ordinary_and_skeleton_scaffolds,
    settle_sparse_coherence_capital,
    sparse_topk_cosine_rbf,
    top_k_eigenvectors_shifted_subspace,
    verify_broad_wording_safety,
    verify_universal_atom_order_invariance,
)
from experiments.molecular_2d_universal_manifold.run_gpu import (
    make_balanced_sign_flips,
    make_stratified_balanced_sign_flips,
)


def test_wording_safety():
    chk = verify_broad_wording_safety()
    assert chk["broad_neutral_leaks"] == 0
    assert chk["broad_axis_neutral_leaks"] == 0
    assert chk["broad_atlas_leaks"] == 0
    assert chk["broad_eval_leaks"] == 0
    assert chk["broad_atlas_vs_eval_2gram_overlap"] == 0
    assert chk["broad_atlas_vs_eval_3gram_overlap"] == 0


def test_atom_order_invariance():
    smis = [
        "Cc1ccccc1O",
        "Cc1ccncc1C(=O)O",
        "FC(F)(F)CCC(O)CO",
        "Clc1ccc(cc1)S(=O)(=O)N",
        "CCCCCCCC(=O)OCC",
    ]
    errs = verify_universal_atom_order_invariance(smis, n_perms=4)
    assert all(v <= 1e-10 for v in errs.values()), errs


def test_ordinary_and_skeleton_scaffold_recomputation():
    # Pyridine scaffold vs benzene skeleton MUST produce BOTH ordinary pyridine AND benzene carbon-skeleton!
    ord_sc, skel_sc = recompute_ordinary_and_skeleton_scaffolds(["Cc1ccncc1O"])
    assert "c1ccncc1" in ord_sc, ord_sc
    assert "c1ccccc1" in skel_sc, skel_sc


def test_stratified_balanced_zero_mean_shuffles():
    y = np.array([0] * 200 + [1] * 200, dtype=np.int64)
    y_pm1 = 2.0 * y - 1.0
    flips = make_stratified_balanced_sign_flips("unit_test_bin", 4, y)
    assert len(flips) == 4
    for f in flips:
        assert abs(float(f.mean())) < 1e-12
        assert abs(float(np.dot(f, y_pm1))) < 1e-12
        assert set(np.unique(f).tolist()) == {-1.0, 1.0}

    grp = np.array([0] * 100 + [1] * 100 + [2] * 100, dtype=np.int64)
    flips_g = make_stratified_balanced_sign_flips("unit_test_grp", 4, grp)
    for f in flips_g:
        for g in (0, 1, 2):
            assert abs(float(f[grp == g].mean())) < 1e-12

    flips_flat = make_balanced_sign_flips("unit_flat", 2, 400)
    assert all(abs(float(f.mean())) < 1e-12 for f in flips_flat)


def test_sparse_subspace_zero_diag_and_monotone_zeronn():
    # Regression test for P1-2: two SEPARATE NumPy slices passed to sparse_topk_cosine_rbf with exclude_self=True!
    rng = np.random.default_rng(7)
    centers = rng.standard_normal((16, 24)).astype(np.float32) * 2.5
    X_big = np.vstack([
        centers[np.repeat(np.arange(16), 20)] + 0.45 * rng.standard_normal((320, 24)).astype(np.float32),
        rng.standard_normal((20, 24)).astype(np.float32),
    ])
    W = sparse_topk_cosine_rbf(X_big[:320], X_big[:320], k=16, sharp=4.0, batch=64, exclude_self=True)
    assert float(np.max(np.abs(W.diagonal()))) == 0.0, "Self-neighbor leaked on separate slices!"
    W = W.maximum(W.T).tocsr()
    assert float(np.max(np.abs(W.diagonal()))) == 0.0
    inv_s = 1.0 / np.sqrt(np.maximum(np.asarray(W.sum(1)).ravel(), 1e-12))
    K = (sparse.diags(inv_s) @ W @ sparse.diags(inv_s)).tocsr()
    _, V, res = top_k_eigenvectors_shifted_subspace(K, dim=16, oversample=16, n_iter=20)
    assert res["top16_max"] < 1e-3, f"High top16 Rayleigh residual: {res}"
    assert "all_max" in res and "all_median" in res
    Z0 = V / np.linalg.norm(V, axis=1, keepdims=True)
    Zf, info, _ = settle_sparse_coherence_capital(K, Z0, steps=15)
    assert info["monotone_gain"]
    assert info["capital_final"] >= info["capital_init"] - 1e-12
    assert info["steps_run"] <= info["steps_requested"]
    assert np.allclose(np.linalg.norm(Zf, axis=1), 1.0, atol=1e-6)


def test_strict_anti_comparative_and_negation_parsers():
    # 1. Comparative benzene mention must NOT earn benzene credit, while keeping polar & ortho!
    p_comp = parse_surgical_3trait_strict(
        "This unknown compound is more polar than typical benzene derivatives and places its sites ortho."
    )
    assert p_comp == {"chem": "unknown", "pol": "polar", "layout": "ortho"}, p_comp

    # 2. Astra M2D-L20 R3 trap: negated polarity list must yield unknown, NOT nonpolar!
    p_neglist = parse_surgical_3trait_strict(
        "The ortho-substituted benzene derivative is not hydrophobic, lipophilic, or oil-loving."
    )
    assert p_neglist == {"chem": "benzene", "pol": "unknown", "layout": "ortho"}, p_neglist

    # 3. Astra M2D-L21 R1 P1-5 regressions (ALL 7 exact cases!):
    p_free_hal = parse_broad_4trait_strict("This molecule is free of halogen atoms.")
    assert p_free_hal["hal"] == "halogen_free", p_free_hal

    p_non_nc = parse_broad_4trait_strict("This compound is non-nitrogen-containing.")
    assert p_non_nc["nitro"] in ("nitrogen_free", "unknown") and p_non_nc["nitro"] != "nitrogen_bearing", p_non_nc

    p_hal_cl = parse_broad_4trait_strict("This compound is halogen-free, but contains chlorine.")
    assert p_hal_cl["hal"] == "conflict", p_hal_cl

    p_unlike_with = parse_surgical_3trait_strict("Unlike benzene with para substituents, this molecule is polar.")
    assert p_unlike_with == {"chem": "unknown", "pol": "polar", "layout": "unknown"}, p_unlike_with

    p_ext_n = parse_surgical_3trait_strict("The ring has nitrogen only in a side chain.")
    assert p_ext_n["chem"] == "unknown", p_ext_n

    p_less_hyd = parse_broad_4trait_strict("This molecule is less hydrophobic than benzene.")
    assert p_less_hyd["pol"] == "unknown", p_less_hyd
    assert p_less_hyd["arom"] == "unknown", p_less_hyd

    p_coord_no = parse_broad_4trait_strict("This molecule contains no nitrogen or halogens.")
    assert p_coord_no["nitro"] == "nitrogen_free" and p_coord_no["hal"] == "halogen_free", p_coord_no

    # 4. Negated lists & contradictions
    p_b_neglist = parse_broad_4trait_strict(
        "This molecule is not hydrophobic, lipophilic, or oil-loving, and is not halogenated, fluorinated, or chlorinated."
    )
    assert p_b_neglist["pol"] == "unknown" and p_b_neglist["hal"] == "unknown", p_b_neglist

    p_b_negarom = parse_broad_4trait_strict(
        "This molecule is not aromatic, benzene-like, or conjugated, and is not nitrogen-free."
    )
    assert p_b_negarom["arom"] == "unknown" and p_b_negarom["nitro"] == "unknown", p_b_negarom

    p_conf = parse_broad_4trait_strict(
        "The molecule is both polar and nonpolar, has an aromatic ring, is nitrogen-free, and is halogenated."
    )
    assert p_conf == {"arom": "aromatic", "pol": "conflict", "nitro": "nitrogen_free", "hal": "halogenated"}, p_conf

    p_neg = parse_broad_4trait_strict(
        "This molecule is a non-aromatic aliphatic framework that is nonpolar, nitrogen-free, and halogen-free."
    )
    assert p_neg == {"arom": "aliphatic", "pol": "nonpolar", "nitro": "nitrogen_free", "hal": "halogen_free"}, p_neg

    p_pos = parse_broad_4trait_strict(
        "This compound contains an aromatic ring system, is polar water-loving, is nitrogen-containing, and is halogenated."
    )
    assert p_pos == {"arom": "aromatic", "pol": "polar", "nitro": "nitrogen_bearing", "hal": "halogenated"}, p_pos


def test_end_to_end_analyze_synthetic():
    """Verify analyze_model recomputes tie-exact prior_cal, raw_lp, signed strata, FG true reversals, and gates."""
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "bundle"
        rdir = Path(td) / "raw"
        bdir.mkdir()
        rdir.mkdir()

        bt_y = np.array([list(c) for _ in range(4) for c in CELLS_16], dtype=np.int32)
        n_bt = len(bt_y)
        fg_b_idx = np.arange(32, dtype=np.int32)

        n_sp = 24
        pc = np.array([i % 2 for i in range(n_sp)], dtype=np.int32)
        pp = np.array([(i // 2) % 2 for i in range(n_sp)], dtype=np.int32)
        pg = np.array([i % 3 for i in range(n_sp)], dtype=np.int32)
        fg_p_idx = np.arange(12, dtype=np.int32)

        np.savez_compressed(
            bdir / "molecular_l21.npz",
            broad_test_y=bt_y,
            broad_fg_test_idx=fg_b_idx,
            l20_test_pair_chem=pc,
            l20_test_pair_pol=pp,
            l20_test_pair_group=pg,
            l20_fg_test_pair_idx=fg_p_idx,
        )

        rng = np.random.default_rng(123)
        unp_b = np.zeros((4, n_bt, 16), dtype=np.float32)
        unp_b[:, :, 0] = 2.0
        true_b_idx = bt_y[:, 0] * 8 + bt_y[:, 1] * 4 + bt_y[:, 2] * 2 + bt_y[:, 3]
        live_b = unp_b.copy()
        for i in range(n_bt):
            live_b[:, i, true_b_idx[i]] += 1.5

        broad_arms = [
            "unpatched", "univ50k_live", "univ50k_settled_fixedq", "univ50k_static",
            "stack_add", "stack_add_raw", "desc_15d",
            "only_arom", "only_pol", "only_nitro", "only_hal",
            "swap_arom_only", "swap_pol_only", "swap_nitro_only", "swap_hal_only",
            "shuf_0", "shuf_1", "shuf_2", "shuf_3", "oracle_16",
        ]
        fc_dict = {}
        for a in broad_arms:
            if a == "unpatched":
                fc_dict[f"toy__broad_fc__{a}"] = unp_b
            elif a in ("univ50k_live", "univ50k_settled_fixedq", "univ50k_static", "oracle_16"):
                fc_dict[f"toy__broad_fc__{a}"] = live_b
            elif a.startswith("swap_"):
                ax_i = ["arom", "pol", "nitro", "hal"].index(a.split("_")[1])
                arr = unp_b.copy()
                flipped = bt_y.copy()
                flipped[:, ax_i] = 1 - flipped[:, ax_i]
                fidx = flipped[:, 0] * 8 + flipped[:, 1] * 4 + flipped[:, 2] * 2 + flipped[:, 3]
                for i in range(n_bt):
                    arr[:, i, fidx[i]] += 1.5
                fc_dict[f"toy__broad_fc__{a}"] = arr
            else:
                fc_dict[f"toy__broad_fc__{a}"] = unp_b + 0.01 * rng.standard_normal(unp_b.shape).astype(np.float32)

        unp_s = np.zeros((4, 2 * n_sp, 12), dtype=np.float32)
        unp_s[:, :, 0] = 2.0
        sites = np.array([[0, 1], [0, 2], [1, 2]])
        live_s = unp_s.copy()
        for pi in range(n_sp):
            for slot in (0, 1):
                c_idx = pc[pi] * 6 + pp[pi] * 3 + sites[pg[pi], slot]
                live_s[:, 2 * pi + slot, c_idx] += 3.0

        surg_arms = [
            "unpatched", "univ50k_live", "univ50k_settled_fixedq", "univ50k_static",
            "stack_add", "stack_add_raw", "desc_15d",
            "only_chem", "only_pol", "only_layout",
            "swap_chem_only", "swap_pol_only", "swap_layout_only",
            "shuf_0", "shuf_1", "shuf_2", "shuf_3", "oracle_12",
        ]
        for a in surg_arms:
            fc_dict[f"toy__surg_fc__{a}"] = (
                unp_s if a == "unpatched"
                else (live_s if a in ("univ50k_live", "univ50k_settled_fixedq", "univ50k_static", "oracle_12")
                      else unp_s + 0.01 * rng.standard_normal(unp_s.shape).astype(np.float32))
            )
        np.savez_compressed(rdir / "fc_toy.npz", **fc_dict)

        def _mk_b_txt(row):
            return (
                f"This molecule is {'aromatic' if row[0] else 'non-aromatic aliphatic'}, "
                f"{'polar' if row[1] else 'nonpolar'}, "
                f"{'nitrogen-containing' if row[2] else 'nitrogen-free'}, "
                f"and {'halogenated' if row[3] else 'halogen-free'}."
            )

        b_fg_live = [_mk_b_txt(bt_y[i]) for i in fg_b_idx]
        b_fg_unp = ["This molecule is aromatic, polar, nitrogen-containing, and halogenated."] * len(fg_b_idx)
        # Swap arom -> flips arom actively to opposite class (true polarity reversal == 100%!)
        b_fg_swap_a = [_mk_b_txt([1 - bt_y[i, 0], bt_y[i, 1], bt_y[i, 2], bt_y[i, 3]]) for i in fg_b_idx]
        # Swap pol -> drops to unknown (accuracy_drop == 100%, polarity_reversal_rate == 0%!)
        b_fg_swap_p = ["This molecule is unknown." for _ in fg_b_idx]
        s_fg_unp = ["This benzene ring is nonpolar and ortho."] * (2 * len(fg_p_idx))
        fg_obj = {
            "broad_direct": {
                "unpatched": b_fg_unp,
                "univ50k_live": b_fg_live,
                "univ50k_settled_fixedq": b_fg_live,
                "univ50k_static": b_fg_live,
                "univ50k_live_a075": b_fg_live,
                "swap_arom_only": b_fg_swap_a,
                "swap_pol_only": b_fg_swap_p,
                "swap_nitro_only": b_fg_unp,
                "swap_hal_only": b_fg_unp,
            },
            "surgical_direct": {
                "unpatched": s_fg_unp,
                "univ50k_live": s_fg_unp,
                "univ50k_settled_fixedq": s_fg_unp,
                "univ50k_static": s_fg_unp,
                "univ50k_live_a075": s_fg_unp,
                "swap_chem_only": s_fg_unp,
                "swap_pol_only": s_fg_unp,
                "swap_layout_only": s_fg_unp,
            },
        }
        (rdir / "fg_toy.json").write_text(json.dumps(fg_obj))

        res = analyze_model("toy", bdir, rdir)
        ba = res["benchmark_A_broad_16way"]
        bb = res["benchmark_B_surgical_8way_on_50k"]
        ls = res["living_vs_static"]
        # Exact tie-fair zero-information baseline: unpatched prior_cal == 0.0625 with ZERO variance across molecules!
        assert ba["fc_table"]["unpatched"]["prior_cal_16way"]["ci95"] == [0.0625, 0.0625], ba["fc_table"]["unpatched"]
        assert bb["fc_table"]["unpatched"]["prior_cal_8way"]["ci95"] == [0.125, 0.125], bb["fc_table"]["unpatched"]
        assert abs(ba["fc_table"]["univ50k_live"]["prior_cal_16way"]["mean"] - 1.0) < 1e-12
        assert abs(ba["fc_table"]["univ50k_live"]["raw_lp_16way"]["mean"] - 0.0625) < 1e-12
        assert len(ba["swap_4x4"]["arom"]["signed_cell_shifts_16"]["arom"]) == 16
        assert len(bb["swap_3x3"]["chem"]["signed_stratum_shifts_4"]["chem"]) == 4
        # Verify FG reversal vs abstention separation!
        tr_a = ba["fg_direct"]["_swap_transitions"]["arom"]["arom"]
        tr_p = ba["fg_direct"]["_swap_transitions"]["pol"]["pol"]
        assert abs(tr_a["polarity_reversal_rate"]["mean"] - 1.0) < 1e-12
        assert abs(tr_p["accuracy_drop"]["mean"] - 1.0) < 1e-12
        assert abs(tr_p["polarity_reversal_rate"]["mean"] - 0.0) < 1e-12
        assert abs(tr_p["to_unknown_rate"] - 1.0) < 1e-12
        # Verify factorized living-vs-static keys exist
        assert "broad_settle_verdict" in ls and "broad_clr_verdict" in ls
        assert "surgical_settle_verdict" in ls and "surgical_clr_verdict" in ls


if __name__ == "__main__":
    test_wording_safety()
    test_atom_order_invariance()
    test_ordinary_and_skeleton_scaffold_recomputation()
    test_stratified_balanced_zero_mean_shuffles()
    test_sparse_subspace_zero_diag_and_monotone_zeronn()
    test_strict_anti_comparative_and_negation_parsers()
    test_end_to_end_analyze_synthetic()
    print("ALL M2D-L21 OFFLINE CPU UNIT TESTS PASSED.")
