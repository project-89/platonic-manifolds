import numpy as np
import pytest

from experiments.molecular_2d_matrix.views import chart
from experiments.molecular_2d_subspace.geometry import normalized, span, residual
from experiments.molecular_2d_domain.corpus import blacklist, scrub
from experiments.molecular_2d_domain.build import counts
from experiments.molecular_2d_domain.score import rank, physical_chart, project, text_chart, table
from experiments.molecular_2d_domain.analyze import hit, interval, decision


def test_boundaries():
    c,f = counts([(np.arange(6),np.array([2,3,6])),(np.array([1,0]),np.array([2]))],6)
    expected = np.zeros((6,6))
    expected[0,1]=expected[1,0]=expected[3,4]=expected[4,5]=1
    expected[3,5]=.5
    np.testing.assert_array_equal(expected,c.toarray())
    np.testing.assert_array_equal(f,[2,2,1,1,1,1])


def test_filter():
    b = blacklist(["First second third, FOURTH-fifth sixth.","Two terms"])
    assert len(b[5])==2 and ("two","terms") in b[2]
    assert scrub(dict(Title="X",Body="<p>1 &amp; 2</p>",Answers=[{"Body":"3"}]))=="X 1 & 2 3"


def test_coincident_candidate():
    r = rank(np.eye(3),np.eye(3)[[0,0,2]],np.tile(np.arange(3),(3,1)))
    np.testing.assert_allclose(hit(r,1),[.5,1/3,1])
    np.testing.assert_allclose(hit(r[:,3:],2),[1,2/3,1])


def test_orthogonal_and_no_test_fit():
    rng = np.random.default_rng(7)
    x,y = rng.normal(size=(50,6)),rng.normal(size=(12,6))
    r = np.linalg.qr(rng.normal(size=(6,6)))[0]
    v = physical_chart(x,y,y,6)
    (a,b,_),t = project(v,x@r,y@r,6)
    np.testing.assert_allclose(a,b)
    np.testing.assert_allclose((a*t).sum(1),1,atol=1e-6)
    z = y@r
    z[3:]*=20
    (p,_,_),q = project(v,x@r,z,6)
    np.testing.assert_allclose(p,a)
    np.testing.assert_allclose(q[:3],t[:3])


@pytest.mark.parametrize("shape",[(1030,1050),(1050,1030)])
def test_leading_axes(shape):
    rng = np.random.default_rng(3)
    x = rng.normal(size=shape)
    q = rng.normal(size=(50,shape[1]))
    a,b,n,_ = text_chart(x,q,16)
    c,d,m,_ = chart(x,q,16)
    np.testing.assert_allclose(n,m)
    np.testing.assert_allclose(a@b.T,c@d.T,atol=1e-5)


def test_word_adjustment():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(20,16))
    y = table(x,8)
    np.testing.assert_allclose(np.linalg.norm(y,axis=1),1)
    v = normalized(x@x.T)
    w = normalized(y@y.T)
    q = span(rng.normal(size=(len(v),3)))
    a,b = residual(v,q),residual(w,q)
    assert abs((a-b*((a@b)/(b@b)))@w)<1e-12


def test_decision_requires_all_halves():
    h = {}
    for size in ("10a","10b"):
        for d in ("chemistry","general","physics","combined"):
            h[size,d,"common_1024"] = np.full((2,256),float(d=="chemistry"))
        for i in range(8):
            h[size,"chemistry",f"permuted_{i}"] = np.zeros((2,256))
    for d in ("counts","gaussian"):
        h["control",d,"common_1024"] = np.zeros((2,256))
    a = {k:np.ones(2) for k in h}
    assert decision(h,a,a)["specificity_pass"]
    h["10a","general","common_1024"][1]=1
    assert not decision(h,a,a)["primary_pass"]
    assert interval(np.ones((2,256)))==[1.,1.]
