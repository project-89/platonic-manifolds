"""Spelling diagnostics fitted without molecular correspondences or test-state calibration."""
import numpy as np

from experiments.molecular_2d_anchors.measure import HISTORY, checked, panel
from experiments.molecular_2d_anchors.bundle import ROOT
from experiments.molecular_2d_contrasts.measure import targets
from experiments.molecular_2d_intervention.maps import _chart
from experiments.molecular_2d_matrix.views import rotate, unit
from experiments.molecular_2d_names.features import WORDS, WORDS_SHA256
from experiments.molecular_2d_triples.maps import spelling
from .prepare import digest


def folds(n):
    return np.array_split(np.random.default_rng(891727).permutation(n), 4)


def cross_fit(names, ref):
    """Out-of-fold least squares through zero in native coordinates."""
    rows = np.zeros((len(ref),3))
    for k, test in enumerate(folds(len(ref))):
        train = np.setdiff1d(np.arange(len(ref)), test)
        codes = spelling([names[j] for j in np.r_[train,test]], len(train))
        x, cm, ca = _chart(codes[:len(train)])
        y, mu, basis = _chart(ref[train])
        prediction = unit((codes[len(train):]-cm) @ ca) @ rotate(x,y)[0]
        radius = np.linalg.norm(ref[train]-mu, axis=1).mean()
        offset = radius * (prediction @ basis.T)
        rows[test,0] = k
        rows[test,1] = np.einsum("ij,ij->i", offset, ref[test]-mu)
        rows[test,2] = np.einsum("ij,ij->i", offset, offset)
    return rows


def coefficient(rows):
    return float(rows[:,1].sum() / rows[:,2].sum())


def adjust(data, key, native, test, names):
    y, mu, basis = _chart(native)
    spell = data["spelling_q"] @ rotate(data["spelling_x"],y)[0]
    cv = cross_fit(names, native)
    alpha = coefficient(cv)
    offset = spell @ basis.T
    radius = np.linalg.norm(native-mu, axis=1).mean()
    charts = {}
    for kind, scale in (("raw",0.), ("calibrated",alpha), ("full",1.)):
        center = mu if scale == 0 else (mu + (radius*scale)*offset).astype(np.float32)
        if key == "state":
            charts[kind] = unit(test-center) @ basis
        else:
            charts[kind] = unit((test-center) @ basis)
    return y, charts, spell, cv


def build(work, data):
    import json
    history = ROOT/"experiments/r3d_v1_molecular_resonance/cache/r3d_v1_1_cohort_dataset.json"
    records = json.loads(checked(history, HISTORY))["items"]
    train = np.array(panel()["train"])
    names = [records[i]["subject"] for i in train]
    y, raw, residual, spelling_only, checks = targets(work,data)
    states = np.load(work/"qwen.npz")["states"].astype(float)
    ref = states[:768].reshape(768,-1)
    test = states[768:].reshape(len(states)-768,-1)
    state = adjust(data, "state", ref, test, names)
    # The primary outcome must be exactly the I5D definition.
    for got, expected in zip((state[0],state[1]["raw"],state[1]["full"],state[2]),
                             (y,raw,residual,spelling_only)):
        np.testing.assert_allclose(got, expected, atol=1e-12, rtol=0)
    if digest(WORDS) != WORDS_SHA256:
        raise ValueError("Atlas archive changed")
    ref = np.load(WORDS)["atlas"][train]
    test = np.load(work/"features/features.npz")["atlas"]
    atlas = adjust(data,"atlas",ref,test,names)
    np.testing.assert_allclose(atlas[0],data["zeronn_x"],atol=1e-12,rtol=0)
    np.testing.assert_allclose(atlas[1]["raw"],data["zeronn_q"],atol=1e-12,rtol=0)
    return state, atlas, checks
