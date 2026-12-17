import numpy as np
import pytest
from rdkit import Chem
from experiments.molecular_2d_matrix.prepare import components
from .verify_pairs import verify_pairs,verify_site
from .structure import contrast


def fixture():
    sm = ["Clc1ccccc1-c1ccccc1","Clc1ccc(-c2ccccc2)cc1"]
    keys,sc,_ = zip(*(components(Chem.MolFromSmiles(s)) for s in sm))
    return dict(smiles=sm,element="Cl",positions=[2,4],key=keys,scaffold=sc[0])


def test_identity_and_wrong_sites():
    row = fixture()
    assert verify_pairs([row])["checked"]==1
    with pytest.raises(ValueError):
        verify_pairs([dict(row,positions=[3,4])])
    assert not verify_site(row["smiles"][0],"F",2)
    assert not verify_site("Fc1cccc(F)c1C","F",2)
    assert not verify_site("Fc1ccc2ccccc2c1C","F",2)


def test_direct_reversing_one_order_and_no_test_self_fit():
    e = np.eye(3)
    x = np.stack([e,-e],axis=1).reshape(6,3)
    v = np.vstack([x,x])
    g = np.tile(np.arange(3),2)
    fit,test = np.arange(3),np.arange(3,6)
    s = contrast(v,g,test,fit)
    np.testing.assert_allclose(s,4*e)
    v[6:8] = v[6:8][::-1]
    np.testing.assert_allclose(contrast(v,g,test,fit),np.diag([-4,4,4]))


def test_numeric_swap_preserves_other_digits():
    from .score import references
    row = dict(name="3-(2-fluorophenyl)-4-methyl",position=2,prose="The fluorine atom is ortho to the other substituent.")
    assert references([row],"systematic","2-4")==["3-(4-fluorophenyl)-4-methyl"]
    assert references([row],"systematic","3-4")==[row["name"]]
    assert references([row],"prose","2-3")==[row["prose"].replace("ortho","meta")]


def test_roles_and_matched_shuffle():
    from .score import probes,differences,shuffled
    text,look = probes()
    t = np.random.default_rng(44).normal(size=(len(text),32))
    for ids in look.values():
        t[ids[:,0]] = t[ids[0,0]]
    diff = differences(t,look)
    np.testing.assert_allclose(diff["words","2-3"][0],2*(t[0]-t[1]))
    e = np.array(["F","Cl","Br"]*20)
    ix = shuffled(np.random.default_rng(2),e)
    np.testing.assert_array_equal(e,e[ix])
    np.testing.assert_array_equal(np.sort(ix),np.arange(len(e)))
    assert (ix!=np.arange(len(e))).any()


def test_one_successful_side_cannot_pass():
    from .analyze import breakdown,independent,samples,null_test
    g = np.repeat(np.arange(3),5)
    v = np.tile([2.,-1.],(2,15,1))
    by = breakdown(v,g)
    assert all(x["assignment"]==1 for x in by.values())
    assert not independent(v,samples(g),by)["passes"]
    assert null_test(np.array([.5,.6,.7]),.6)["p"]==.75
