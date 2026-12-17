from itertools import permutations
import numpy as np

from .analyze import decision, individual, summary, top, wins
from .pack import SETS, TERMS, occurrences
from .score import FAMILY, SUPPORT, TOL, centered, compare, prototypes


def test_ties_and_optimal_assignments():
    np.testing.assert_equal(wins(np.array([-2, -1, 0, 1, 2])*TOL), [0, .5, .5, .5, 1])
    np.testing.assert_equal(top(np.array([[2., 2., 0.]])), [[.5, .5, 0]])
    for n in (2, 3):
        x = np.ones((1, 1, n, n))
        y = np.zeros((1, 1, n*(n-1)//2))
        z = summary(x, y)
        assert z["individual"] == z["paired"] == 0.5
        assert z["nearest"] == 1/n and z["assignment"] == 1/len(z["mappings"])
        assert z["inclusive_tail"] == 1
        z = summary(x*np.eye(n), y+1)
        assert z["individual"] == z["paired"] == z["nearest"] == z["assignment"] == 1
        assert z["inclusive_tail"] == 1/len(z["mappings"])


def test_global_shuffle():
    x = np.random.default_rng(234).integers(-2, 3, size=(2, 15, 3, 3))
    z = summary(x, np.ones((2, 15, 3)))
    for p, score in zip(permutations(range(3)), z["mappings"]):
        assert score == np.mean([wins(a[i, p[i]] - a[i, j]) for bank in x for a in bank
                                 for i in range(3) for j in range(3) if j != p[i]])


def test_assignment_can_hide_bad_individual_readout():
    # One description always wins. The small positive diagonal breaks assignment ties.
    z = summary((np.array([0, 2, 4]) + np.eye(3))[None, None], np.ones((1, 1, 3)))
    assert z["individual"] == .5 and z["paired"] == z["assignment"] == 1
    x = np.eye(3)[None]
    s, d = compare(centered(x), centered(x))
    np.testing.assert_allclose(d, 1)
    np.testing.assert_equal(individual(s), 1)


def test_support():
    assert set(FAMILY) == set(SETS)
    x = np.random.default_rng(612).normal(size=(15, 3, 6))
    for i, ids in enumerate(SUPPORT):
        assert len(ids) in (6, 8)
        assert all(SETS[j][0] != SETS[i][0] and FAMILY[SETS[i]] != FAMILY[SETS[j]] for j in ids)
        y = x.copy()
        y[[j for j in range(15) if j not in ids]] = 10
        np.testing.assert_array_equal(prototypes(x)[i], prototypes(y)[i])


def test_controls_cannot_rescue_primary():
    def bank(v):
        return dict(primary=dict(individual=v, by_term=dict.fromkeys(TERMS, v),
                    by_writer=dict.fromkeys("abc", v), upper_count=1),
                    control=dict(individual=1))
    g = {k: bank(.5) for k in ("random", "counts")}
    for r in ("", "100a_", "100b_"):
        g[r+"chemistry"] = bank(.75)
        g[r+"general"] = g[r+"scrambled"] = bank(.6)
    assert decision(g)["chemistry_specific"]
    g["100a_chemistry"]["primary"]["by_writer"]["b"] = .50
    assert decision(g)["outcome"] == "fail"
    g["100b_chemistry"]["control"]["individual"] = .5
    assert decision(g)["outcome"] == "inconclusive"


def test_occurrences():
    # Initial match split across documents, alphabetic extension, valid end and dash.
    arr = np.array([1, 2, 1, 2, 3, 1, 2, 1, 2, 0])
    alpha = np.array([False, False, True, True])
    np.testing.assert_equal(occurrences(arr, np.array([1, 7, 10]), [1, 2], alpha), [5, 7])
