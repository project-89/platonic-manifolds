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
