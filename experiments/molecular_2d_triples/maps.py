"""Reuse I3's five frozen routes and add a privileged orthographic comparison."""
import numpy as np

from experiments.molecular_2d_intervention.maps import _chart
from experiments.molecular_2d_matrix.views import rotate, unit
from experiments.molecular_2d_names import maps as i3
from experiments.molecular_2d_sites.panel import inputs


def spelling(names, n):
    """Binary 1-3 character grams with word boundaries, vocabulary from fit rows only."""
    def grams(word):
        text = "^" + word.casefold() + "$"
        return {text[i:i+k] for k in (1,2,3) for i in range(len(text)-k+1)}
    codes = list(map(grams,names))
    vocab = sorted(set.union(*codes[:n]))
    return unit(np.array([[g in row for g in vocab] for row in codes],dtype=float))


def project(tag, panel, features, states):
    out = i3.project(tag,panel,features,states,width=3)
    tr = np.asarray(panel["train"])
    ref = i3._reference(tag,tr).reshape(len(tr),-1)
    y, mu, basis = _chart(ref)
    radius = np.linalg.norm(ref-mu,axis=1).mean()
    old = inputs()[0]
    names = [old[i]["subject"] for i in tr] + [r["subject"] for r in panel["rows"]]
    codes = spelling(names,len(tr))
    x, center, axes = _chart(codes[:len(tr)])
    z = unit((codes[len(tr):]-center) @ axes) @ rotate(x,y)[0]
    out["spelling"] = (mu + radius*(z @ basis.T)).reshape(out["live"].shape).astype(np.float32)
    return out, mu


def geometry(patches, mu):
    """All nine centered scores and I3's normalized pair-difference cosines."""
    def centered(x):
        return x.reshape(len(x),3,-1).astype(float)-mu

    def normalize(x):
        n = np.linalg.norm(x,axis=-1,keepdims=True)
        return np.divide(x,n,out=np.zeros_like(x),where=n>0)

    def differences(x):
        return normalize(x[:,:1]-x[:,1:])

    t = centered(patches["native"])
    matrices, cosines = [], []
    for block in patches.values():
        p = centered(block)
        matrices.append(normalize(p) @ normalize(t).swapaxes(-1,-2))
        cosines.append((differences(p)*differences(t)).sum(-1))
    return dict(arms=np.array(list(patches)), scores=np.stack(matrices), cosines=np.stack(cosines))
