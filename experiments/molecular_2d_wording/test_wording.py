import numpy as np
from .score import SITES, axes, margins, cosine, N_PERM
from .analyze import single, assigned, summary, bootstrap, permutation_test, verdict


def test_contrasts_and_partner_independence():
    text = np.arange(36,dtype=float).reshape(6,6)
    q = np.random.default_rng(7).normal(size=(6,6))
    group = np.array([2,0,1])
    got = margins(q,axes(text),group)
    for j,g in enumerate(group):
        for k in range(2):
            for m in range(2):
                a,b = SITES[g][::1-2*m]
                scores = q[2*j+m]@text[3*k:3*k+3].T
                np.testing.assert_allclose(got[k,j,m],2*(scores[a]-scores[b]))
    q[1] *= -1
    np.testing.assert_array_equal(got[:,:,0],margins(q,axes(text),group)[:,:,0])


def test_same_answer_is_half_and_assignment_can_pass():
    v = np.array([[[[3.,-1.],[1.,1.],[-2.,-1.],[0.,0.]]]])
    np.testing.assert_array_equal(single(v),[[.5,1.,0.,.5]])
    np.testing.assert_array_equal(assigned(v),[[1.,1.,0.,.5]])
    s = summary(v)
    assert s["both"]==s["neither"]==s["same"]==s["any_tie"]==.25


def test_direction_and_undefined_cosine():
    c,ok = cosine(np.array([[[0.,0.]],[[0.,-1.]],[[0.,2.]]]))
    np.testing.assert_array_equal(ok[:,0],[False,True,True])
    np.testing.assert_array_equal(c[:,0],[0.,-1.,1.])


def test_draws_and_hypothesis_are_not_independent_trials():
    v = np.tile([3.,-1.],(2,8,9,1))
    trials = np.zeros((2,N_PERM,9),np.uint8)
    trials[0,:7] = 32
    trial,rates = permutation_test(trials,v)
    assert trial["exceed_or_tie"]==7 and trial["p"]==.008
    assert rates[4]==.5 and rates[8]==0.
    cell = np.tile(np.arange(9),5)
    ix = bootstrap(cell)
    assert all((cell[ix]==j).sum(1).min()==5 for j in range(9))


def test_one_writer_or_one_comparison_cannot_rescue_the_primary():
    good = dict(draws=[.6,.6],interval=[.56,.64])
    res = dict(familiar=dict(single=good),unfamiliar=dict(single=good,
               by_group={g:dict(individual=.6) for g in range(3)}),
               a=dict(individual=.60),b=dict(individual=.60))
    gains = {k:dict(draws=[.1,.1],interval=[.06,.14]) for k in
             ("shuffle","counts","general","scrambled","random")}
    assert verdict(res,gains,dict(p=.001))["specificity"]
    gains["random"]["interval"][0] = 0.
    assert not verdict(res,gains,dict(p=.001))["specificity"]
    res["b"]["individual"] = .5
    assert not verdict(res,gains,dict(p=.001))["transfer"]
