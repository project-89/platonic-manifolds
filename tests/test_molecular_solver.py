"""Synthetic M2D-03B integration tests."""
import json
import numpy as np
import pytest
from experiments.molecular_2d_solvers import solver as s


def test_radius_and_zero_policy():
    x = np.array([[2.,0.], [1.,0.], [-2.,0.], [2.,0.], [0.,0.]])
    r, scores = s.readouts(x, 3)
    assert list(r) == [2,1,2,2,0]
    np.testing.assert_allclose(scores['angular'][0], [1,1,-1])
    np.testing.assert_allclose(scores['radial'][0], [1,.8,1])
    np.testing.assert_allclose(scores['joint'][0], [1,.8,-1])
    for v in scores.values():
        np.testing.assert_array_equal(v[1], 0)


def test_lohe_relaxation():
    # K has eigenvalues 1 and -1. For gamma=1 first mode alone gets trace 2.
    assert s.lohe_optimum(np.array([1.,-1.]), 1) == pytest.approx(.5)
    # gamma=4 gives masses 1.5 and .5
    assert s.lohe_optimum(np.array([1.,-1.]), 4) == pytest.approx(-.75)


def test_query_isolation_and_callback(monkeypatch, tmp_path):
    monkeypatch.setattr(s.c, 'POOLS', (16, 36))
    rng = np.random.default_rng(40)
    x = rng.random((44,36))
    x[:36] += x[:36].T
    np.fill_diagonal(x, 0.)
    y = np.arange(36)%5
    args = dict(d=7, caps=(3,7))
    rec = s.evaluate(x, y, 3, timing=tmp_path/'times', **args)
    json.dumps(rec, allow_nan=False)
    times = json.loads((tmp_path/'times').read_text())
    x[-1] = rng.random(36)
    again = s.evaluate(x, y, 3, **args)
    assert list(rec['diagnostics'].keys())[:4] == list(s.SPECTRAL)
    assert set(rec['diagnostics']) == set(s.chart_keys((3,7)))
    for key, diag in rec['diagnostics'].items():
        check = again['diagnostics'][key]
        assert diag['radius'][:-1] == check['radius'][:-1]
        assert diag['recovery'] == check['recovery']
        if key.endswith('/7'):
            path = times[key[:-2]]['path']
            assert path[-1][1:] == [diag['iterations'], diag['evaluations'],
                                    diag['objective'], diag['gradient']]
            assert len(path) == diag['iterations']+1
    for m, scores in rec['pools'].items():
        assert len(scores) == 61
        for arm, row in scores.items():
            for field, a in row.items():
                assert a[:-1] == again['pools'][m][arm][field][:-1]
