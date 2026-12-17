import numpy as np
import pytest
from rdkit import Chem, DataStructs

from experiments.molecular_2d_matrix.prepare import components
from .score import assignment, credit, probes, differences
from .verify_pairs import verify_pairs


def test_roles_and_candidate_order():
    strings,look = probes()
    t = np.random.default_rng(93).normal(size=(len(strings),8))
    for ix in look.values():
        t[ix[:,0]] = t[ix[0,0]]
    d = differences(t,look)
    assert all(not x[1].any() and not x[2].any() for x in d.values())
    assert np.array_equal(d["names","9-17"][0],2*(t[0]-t[1]))
    t[look["names","9-17"][1,0],0] += 1
    with pytest.raises(AssertionError):
        differences(t,look)


def test_assignment_antisymmetry_and_bias():
    x = np.array([[3,0,0],[2,0,0],[1,0,4],[1,0,1]],float)
    axes = np.eye(3)
    ix = np.array([0,2])
    score = assignment(x,axes,ix)
    np.testing.assert_array_equal(score,[[3,-2],[4,-1]])
    margin = score.sum(1)
    np.testing.assert_array_equal(-margin,assignment(x,-axes,ix).sum(1))
    np.testing.assert_array_equal(-margin,assignment(x[[1,0,3,2]],axes,ix).sum(1))
    assert credit(margin).mean()==1 and credit(score).mean()==.5
    assert credit(np.array([0.,1e-11,-1e-11])).mean()==.5


def test_oracle_rejects_a_second_change():
    smiles = ["Fc1ccc(-c2ccncc2OCC(=O)N)cc1","Clc1ccc(-c2ccncc2OCC(=O)N)cc1"]
    keys,scafs,fps = zip(*(components(Chem.MolFromSmiles(s)) for s in smiles))
    pair = dict(smiles=smiles,elements=(9,17),scaffold=scafs[0],key=keys,
                similarity=DataStructs.TanimotoSimilarity(*fps))
    assert verify_pairs([pair])["checked"]==1
    with pytest.raises(ValueError):
        verify_pairs([pair,pair])
    with pytest.raises(ValueError):
        verify_pairs([dict(pair,smiles=[smiles[0],smiles[1]+"C"])])


def test_draws_share_the_same_pair_and_bias_cancels():
    from .analyze import compare,samples,summaries
    group = np.repeat(np.arange(3),4)
    ix = samples(group)
    assert np.all(group[ix]==group)
    a = compare(np.stack([np.zeros(12),np.ones(12)]),ix)
    assert a["mean"]==.5 and a["interval"]==[.5,.5] and not a["passes"]
    b = summaries(np.array([[[1.,-1.],[1.,-1.]]]))
    assert b["assignment"]==.5 and b["single"]==.5 and b["both"]==0
