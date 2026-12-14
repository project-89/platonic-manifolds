"""Synthetic tests for the M2D-03A ranking controls."""
import numpy as np
from experiments.molecular_2d_solvers import common as c, profile


def test_adverse_threshold_and_direct_term():
    refs = np.array([[0., 1.], [1., 0.]])
    q = c.normalize(np.array([[.8, .2], [.2, .8]]))
    top = np.array([[0, 1], [1, 0]])
    a = q @ refs.T
    before, after = profile.adverse(a, q, refs, top)
    assert before.tolist() == [[1, 0], [1, 0]]
    assert after.tolist() == [[0, 0], [0, 0]]
    assert np.allclose((a + q)[:, 0], (a + q)[:, 1])


def test_entire_row_ranking_and_permuted_control(monkeypatch):
    rng = np.random.default_rng(22)
    s = rng.integers(1, 8, size=(47, 38)).astype(float)
    np.fill_diagonal(s, 0)
    monkeypatch.setattr(c, 'POOLS', (16, 38))
    y = np.arange(38) % 4
    data = profile.evaluate(s, y, 121)
    assert any(data['edge_changed'])
    q, refs = c.normalize(s)[38:], c.normalize(s)[:38]
    for m in c.POOLS:
        block = data['pools'][str(m)]
        direct = block['scores']['direct']
        assert np.array_equal(c.baseline.predict(s[38:, :m], y[:m]), direct['pred'])
        assert np.array_equal(sorted(block['permutation']), np.arange(m))
        assert np.all(np.array(block['masked_rank']) <= block['rank'])
        sim = q @ refs[:m].T + refs.max()*q[:, block['permutation']]
        assert np.array_equal(c.baseline.predict(sim, y[:m]), block['scores']['permuted']['pred'])


def test_vote_rules_and_core_floor():
    s = np.array([[.5, .9, .3, .2, .1, .1, .1, .1, .1, .1, -.5]])
    y = np.array([0,1,0,0,0,0,0,1,1,1,1])
    assert c.weighted(s, y).tolist() == [0]
    # Same winning count, closest class wins. Weighted ties favor the lower ID.
    s[0, :10] = 1
    y[:10] = np.arange(10) % 2
    assert c.baseline.predict(s, y)[0] == 0
    assert c.baseline.predict(s[:,::-1], y[::-1])[0] == 1
    assert c.weighted(s[:,::-1], y[::-1])[0] == 0
    x = np.array([[1.], [1.]])
    assert np.isclose(c.recovery(x, np.eye(2))['lower'], 1)
    assert c.recovery(x, x)['lower'] == 0
