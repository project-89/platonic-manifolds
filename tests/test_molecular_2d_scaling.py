"""Regression tests for the exploratory, structure-grouped 2D sweep."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.molecular_2d_scaling import analyze as report
from experiments.molecular_2d_scaling import cohort as data
from experiments.molecular_2d_scaling import sweep


def test_nested_references_and_intact_folds():
    rows = json.loads(data.sources()[0].read_bytes())["items"]
    groups = np.array([r["cluster_id"] for r in rows])
    folds = data.grouped_folds(groups)
    assert np.bincount(folds).tolist() == [203, 202, 202, 202, 202]
    for fold in range(data.FOLDS):
        for draw in range(data.DRAWS):
            order, seed = data.training(fold, draw, folds, 632)
            assert seed == data.SEED + data.FOLDS * draw + fold
            assert not set(groups[order[:768]]) & set(groups[folds == fold])
            assert len(set(order)) == 1280
            assert min(order[768:]) >= len(groups)


def test_graph_loo_and_held_out_isolation():
    rng = np.random.default_rng(7)
    desc = rng.normal(size=(40, 15))
    sim = rng.uniform(size=(40, 40))
    sim = sim + sim.T
    tr, te = np.arange(32), np.arange(32, 40)
    kt, cross, raw = sweep.graph(sim, desc, tr, te)
    assert not np.diag(cross).any()
    assert np.array_equal(kt, kt.T)
    desc[-1] *= 200
    sim[-1] = 1e3
    kt2, cross2, raw2 = sweep.graph(sim, desc, tr, te)
    np.testing.assert_array_equal(kt, kt2)
    np.testing.assert_array_equal(cross[:-1], cross2[:-1])
    np.testing.assert_array_equal(raw[:-1], raw2[:-1])


def test_graph_agrees_with_archived_e7c_implementation():
    pytest.importorskip("rdkit")
    from experiments.zero_nn_e7_frontier import build_e7_frozen_artifacts as e7
    rows = json.loads(data.sources()[0].read_bytes())["items"][::23]
    feats = [e7.compute_rdkit_physics(r["smiles"]) for r in rows]
    k = np.zeros((len(rows), len(rows)))
    for key, weight in (("fp4", .45), ("fp6", .25), ("maccs", .20)):
        fps = [p[key] for p in feats]
        k += weight * np.array([e7.DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps])
    desc = np.stack([p["desc"] for p in feats])
    kt, cross, _ = sweep.graph(k, desc, np.arange(32), np.arange(32, len(rows)))
    old, ref, _, _ = e7.build_mol_coupling_blocks_sym_loo(feats, 32, knn_k=25)
    np.testing.assert_allclose(kt, old, rtol=1e-13)
    np.testing.assert_allclose(cross, ref, rtol=1e-13)


def test_vote_ties_swap_signs_and_eligibility():
    y = np.array([8, 7] * 5)
    assert sweep.predict(np.ones((1, 10)), y).item() == 8
    labels = np.array([0, 0, 0, 1])
    groups = np.array([4, 4, 5, 6])
    i, j = sweep.pairs(labels, groups)
    assert list(zip(i, j)) == [(0, 2), (1, 2)]
    a = np.array([[1.], [-1.], [0.], [0.]])
    b = np.array([[1.], [1.], [0.], [0.]])
    assert sweep.assignments(a, b, (i, j)) == "20"
    np.testing.assert_array_equal(report.outcomes("201"), [1., 0., .5])
    assert sweep.assignments(a, np.ones_like(b), (i, j)) == "11"
    assert report.disjoint_count(zip(i, j), groups, labels == 0) == 1


def test_fixed_label_readout_cannot_see_extra_labels():
    rng = np.random.default_rng(4)
    z = rng.normal(size=(256, 16))
    q = z[128:132]
    tr = np.arange(256)
    te = np.arange(256, 260)
    y = np.zeros(260, dtype=int)
    y[128:] = 1
    raw = np.zeros((4, 256))
    raw[:, 128:] = 1
    out = sweep.readouts(z, {"profile": q}, tr, te, y, ([], []), {}, raw)
    assert out["raw"]["available"] == [1] * 4
    assert out["raw"]["fixed_labels"] == [0] * 4
    assert out["profile"]["fixed_labels"] == [0] * 4


def test_class_weights_and_marginal_contrasts():
    y = np.array([0, 0, 0, 1, 2])
    w = report.weights(y, y != 2)
    np.testing.assert_allclose(w, [1 / 6] * 3 + [.5, 0])
    hits = np.zeros((5, 5, len(sweep.ARMS), 2, 5))
    hits[3:, :, -1, 1] = 1
    delta = report.contrasts(hits)
    assert np.all(delta["fixed_labels_size"] == 0)
    assert np.all(delta["available_size"] == 1)
    assert np.all(delta["available_extension"] == 0)
    assert np.all(delta["more_labels_at_768"] == 1)
    result = report.sensitivity(y, np.full(5, .2), delta)
    np.testing.assert_allclose(result["available_size"]["interval"], [1., 1.])


def test_long_budget_comparison_uses_only_endpoint_cells():
    hits = np.zeros((2, 2, len(sweep.ARMS), 2, 5))
    hits[1, 1, -1, 0] = 1.
    delta = report.contrasts(hits)
    assert "fixed_labels_extension" not in delta
    assert np.all(delta["fixed_labels_size"] == .5)
    assert np.all(delta["fixed_labels_width"] == .5)
    assert np.all(delta["fixed_labels_interaction"] == 1)


def test_positive_spectrum_width_and_scale():
    from experiments.molecular_2d_scaling.spectrum import reference
    eig = np.array([-10., 0., 1., 2., 3.])
    ref = reference(eig)
    assert ref["d95"] == 3
    assert ref["relaxed_pr"] == pytest.approx(36 / 14)
    assert reference(eig * 4) == ref
    row = reference(np.ones(32))
    assert row["retained"][:2] == [.5, 1.]
    assert row["d95"] == 31


def test_retained_summaries_and_width_table():
    from experiments.molecular_2d_scaling.spectrum import RESULTS, summarize
    for directory, filename in (("raw", "summary.json"), ("long", "long_summary.json")):
        saved = json.loads((RESULTS / filename).read_bytes())
        computed = report.analyze(RESULTS / directory)
        assert computed["fits"] == saved["fits"]
        assert computed["strict_disjoint_greedy"] == saved["strict_disjoint_greedy"]
        for key, effect in computed["contrasts"].items():
            expected = saved["contrasts"][key]
            assert effect["delta"] == pytest.approx(expected["delta"], abs=1e-12)
            np.testing.assert_allclose(effect["interval"], expected["interval"], atol=1e-12)
    spectrum = json.loads((RESULTS / "spectrum.json").read_bytes())
    for actual, expected in zip(summarize(spectrum["rows"]), spectrum["summary"], strict=True):
        assert actual["d95"] == expected["d95"]
        assert actual["relaxed_pr"] == pytest.approx(expected["relaxed_pr"])
        np.testing.assert_allclose(actual["retained"], expected["retained"])
