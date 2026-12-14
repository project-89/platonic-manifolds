"""M2D-02 regression checks that require no model weights or network."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.molecular_2d_geometry import experiment as exp
from experiments.molecular_2d_geometry import representations as rep


def toy():
    rng = np.random.default_rng(17)
    x = {k: rng.uniform(size=(53, 53)) for k in ("atom_pairs", "ecfp4", "maccs", "e7c")}
    x = {k: (v + v.T) / 2 for k, v in x.items()}
    x.update(desc=rng.normal(size=(53, 15)), traces=rng.normal(size=(53, 16)))
    return x, np.arange(40), np.arange(40, 53)


def test_no_query_leakage_and_e7c_parity():
    x, tr, te = toy()
    orig = {k: rep.kernel(x, k, tr, te) for k in rep.METHODS}
    kt, cross, direct = exp.baseline.graph(x["e7c"], x["desc"], tr, te)
    train, sparse, rows = rep.blocks(orig["e7c"])
    np.testing.assert_array_equal(kt, train)
    np.testing.assert_array_equal(cross, rows)
    np.testing.assert_array_equal(direct, orig["e7c"][len(tr):])
    assert np.all((sparse > 0).sum(1) == 25)
    assert not np.any(np.diag(rows))
    for v in x.values():
        v[-1] *= 100
    for k in rep.METHODS:
        np.testing.assert_array_equal(orig[k][:-1], rep.kernel(x, k, tr, te)[:-1])


def test_shuffle_and_query_law_preserve_support():
    x, tr, te = toy()
    kt, _, rows = rep.blocks(rep.kernel(x, "ecfp4", tr, te))
    _, bath = exp.baseline.solve_coherence_capital_lohe(kt, dim=8, p=.5, steps=40, seed=12)
    q = rows[len(tr):]
    initial = bath.Z_anchors.copy()
    live = exp.baseline.query_edges(q, bath, 8)
    control = exp.shuffle_ratios(q, live, 9)
    np.testing.assert_array_equal(initial, bath.Z_anchors)
    np.testing.assert_array_equal(q > 0, control > 0)
    np.testing.assert_allclose(np.linalg.norm(control, axis=1), np.linalg.norm(live, axis=1))
    assert np.all((.547 * q <= live) & (live <= 1.506 * q))
    assert not np.allclose(control, live)
    np.testing.assert_allclose(exp.baseline.insert(q, bath, query_steps=0),
                               exp.normalize(q @ initial), atol=1e-12)


def test_tie_and_short_support_accounting():
    sim = np.eye(12)
    raw_top = np.argsort(-sim, kind="stable")[:, :10]
    obs = exp.record(sim, np.arange(12), raw_top)
    assert all(obs["tied"]) and all(obs["zero_cut"])
    assert obs["retained"] == [10] * 12
    assert obs["pred"] == list(range(12))


def test_heat_trace_atom_order_and_bond_order():
    chem = pytest.importorskip("rdkit.Chem")
    mol = chem.MolFromSmiles("CC=CO")
    np.testing.assert_allclose(rep.heat(mol), rep.heat(chem.RenumberAtoms(mol, [1, 3, 2, 0])))
    assert not np.allclose(rep.heat(mol), rep.heat(chem.MolFromSmiles("CCCO")))


def test_locked_outcomes_and_rendered_report():
    import json
    from experiments.molecular_2d_geometry.analyze import summarize
    from experiments.molecular_2d_geometry.report import RESULTS, render
    original = json.loads((RESULTS / "summary.json").read_bytes())
    rebuilt = summarize(RESULTS / "raw")
    assert rebuilt["parent_prediction_mismatches"] == 0
    assert rebuilt["fits"] == len(rep.METHODS) * rep.source.DRAWS * rep.source.FOLDS
    for k, v in rebuilt["contrasts"].items():
        assert v["delta"] == pytest.approx(original["contrasts"][k]["delta"], abs=1e-12)
        np.testing.assert_allclose(v["interval"], original["contrasts"][k]["interval"], atol=1e-12)
    assert render() + "\n" == (RESULTS / "stages.html").read_text()


def test_spectral_certificate_on_all_archived_training_graphs():
    import json
    data = json.loads((rep.BASE / "spectrum.json").read_bytes())
    for row in data["rows"]:
        v = np.maximum(np.array(row["eigenvalues"])[::-1], 0.)
        mass = np.cumsum(v ** 2)
        pr = v.sum() ** 2 / mass[-1]
        bound = min(len(v), int(np.ceil(5 * pr)))
        crossing = int(np.searchsorted(mass, .95 * mass[-1])) + 1
        assert crossing <= bound
        residual = mass[-1] - mass
        assert np.all(4 * np.arange(1, len(v) + 1) * residual <= v.sum() ** 2 + 1e-10)
