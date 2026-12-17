import numpy as np
from .recheck import holm,orders


def test_holm_order_and_monotonicity():
    assert holm(dict(a=.01,b=.005,c=.9,d=.007))==dict(a=.021,b=.02,c=.9,d=.021)


def test_labels_permute():
    a = orders(8,17)
    assert a.shape==(1000,8)
    np.testing.assert_array_equal(a[0],np.arange(8))
    assert np.all(np.sort(a,axis=1)==np.arange(8))
    assert not np.array_equal(a[1],a[0])
