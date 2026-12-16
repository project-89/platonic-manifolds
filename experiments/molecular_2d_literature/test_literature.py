import numpy as np
import pytest

from experiments.molecular_2d_domain.build import counts as previous
from experiments.molecular_2d_literature import build, acquire


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    so = tmp_path_factory.mktemp("lib")/"window.so"
    build.compile_window(so)
    return so


@pytest.mark.parametrize("n,v",[(40,8),(500000,512),(200000,50257)])
def test_window(lib,n,v):
    rng = np.random.default_rng(331)
    seq = rng.integers(v,size=n,dtype=np.int32)
    end = np.unique(np.r_[1,2,5,rng.integers(6,n,100),n])
    expected,_ = previous([(seq,end)],v)
    got = build.counts(lib,seq,end,v)
    assert (expected!=got).nnz==0
    assert got.has_canonical_format


def test_article_boundaries(lib):
    x = np.arange(10)
    mat = build.counts(lib,x,np.array([1,3,8,9,10]),10).toarray()
    assert mat[1,2]==1 and mat[0,1]==mat[2,3]==mat[7,8]==0
    assert mat[3,7]==.25


def test_shuffle():
    seq = np.arange(10000,dtype=np.uint16)
    changed = seq.copy()
    build.reorder_words(changed,np.array([23,904,10000]),np.arange(10000)%3==0,4)
    assert (changed==seq).mean()<.02
    assert np.all(np.diff(changed.astype(int))[seq[:-1]%3!=2]==1)
    for a,b in [(0,23),(23,904),(904,10000)]:
        np.testing.assert_array_equal(np.sort(changed[a:b]),seq[a:b])


def test_journal_filter():
    assert acquire.CHEM.search("Molecules.")
    assert acquire.CHEM.search("J Org Chem.")
    assert not acquire.CHEM.search("Biochemistry.")
    assert acquire.ADJACENT.search("Biochemistry.")
    assert not acquire.CHEM.search("PLoS One.")


def test_contrasts_average_draws_before_bootstrap():
    from experiments.molecular_2d_literature.analyze import compare
    # Draw A is always a hit, draw B always misses. Control ties across cutoff.
    x = np.zeros((2,2,256,5))
    x[...,1] = 1
    x[1,...,0] = 10
    y = x[:1].copy()
    y[...,0],y[...,1] = 9,2
    result = compare(x,y)
    assert result["interval"]==[0.,0.] and result["same"]==512
    assert result["by_draw_panel"]==[[.5,.5],[-.5,-.5]]
    assert not result["both_draws"]


def test_positive_average_cannot_rescue_one_panel():
    from experiments.molecular_2d_literature.analyze import compare
    x = np.zeros((2,2,256,5))
    x[...,1] = 1
    y = x.copy()
    y[...,0] = 10
    x[0,0,...,0] = 10
    result = compare(x,y)
    assert result["gain"]==.75 and result["interval"]==[.75,.75]
    assert result["both_draws"] and not result["all_cells"]


def test_other_panel_cannot_affect_rotation():
    from experiments.molecular_2d_domain.score import physical_chart, project
    rng = np.random.default_rng(190)
    x = physical_chart(rng.normal(size=(72,16)),rng.normal(size=(24,16)),rng.normal(size=(24,16)),8)
    t = rng.normal(size=(72,18))
    y = rng.normal(size=(24,18))
    preds,targets = project(x,t,y,8)
    y[12:] *= -20
    other,changed = project(x,t,y,8)
    np.testing.assert_array_equal(other,preds)
    np.testing.assert_array_equal(changed[:12],targets[:12])


def test_test_only_bound_with_reflection_and_padding():
    from experiments.molecular_2d_literature.oracle import optimum
    x = np.eye(4)
    y = np.pad(x*[-1,1,1,1],((0,0),(0,3)))
    assert optimum(x,y,directions=True)[0]=={"best":1.,"min_rms":0.}
    assert optimum(x,y/2,directions=False)[0]=={"best":.5}
    assert optimum(x,np.tile(y[0],(4,1)),directions=True)[0]["best"]==.5


def test_overlap_with_and_without_count_direction():
    from experiments.molecular_2d_literature.overlap import split
    x,y = np.eye(2)
    a = (x+y)/np.sqrt(2)
    np.testing.assert_allclose(split(a,a,x)["along_counts"],.5)
    np.testing.assert_allclose(split(a,a,x)["orthogonal"],.5)
    np.testing.assert_allclose(split(x,x,y)["orthogonal"],1.)
    np.testing.assert_allclose(split(x,x,x)["orthogonal"],0.)
