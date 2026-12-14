"""Fixed rank-two readout with optional fit-only PC1 removal and matched profiles."""
import numpy as np

from experiments.molecular_2d_aspects.geometry import Basis
from experiments.molecular_2d_multiview.geometry import expand
from experiments.molecular_2d_subspace.geometry import half, normalized, residual, span

RANK=2
MODES=("raw","matched","adjusted")
SEED=891275
DRAWS=199


def center(x,fit,deflate):
    mean=x[fit].mean(0)
    z=x-mean
    pc=Basis(x[fit]).right[:,0]
    if deflate:
        z=z-np.outer(z@pc,pc)
    return z,pc


def contrast(g):
    # Adjacent rows make a pair. All profile comparisons ignore the diagonal.
    return g[::2,::2]+g[1::2,1::2]-g[::2,1::2]-g[1::2,::2]


def length_one(x):
    n=np.linalg.norm(x)
    if n<=1e-12 or not np.isfinite(n):
        raise ValueError("No remaining profile variation")
    return x/n


class Target:
    def __init__(self,g,lexical):
        self.g=g
        self.pairs=contrast(g)
        # U-centering terms cancel in every off-diagonal pair difference.
        self.words=np.column_stack([half(contrast(expand(col,len(g)))) for col in lexical.T])
        self.space=span(self.words)
        self.profile=self.views(g)

    def views(self,g):
        v=half(contrast(g))
        return normalized(g),length_one(v),length_one(residual(v,self.space))

    def score(self,grams):
        x=[self.views(g) for g in grams]
        return np.array([[a@b for a,b in zip(v,self.profile)] for v in x])

    def jackknife(self,on,off):
        # Drop both members together and recompute normalization and lexical span.
        n=len(self.pairs)
        i,j=np.triu_indices(n,1)
        values=[]
        gs=(on,off,self.g)
        deltas=[half(contrast(g)) for g in gs]
        for k in range(n):
            keep=np.arange(2*n)//2!=k
            edges=(i!=k)&(j!=k)
            sub=span(self.words[edges])
            raw=[normalized(g[keep][:,keep]) for g in gs]
            paired=[length_one(v[edges]) for v in deltas]
            adjusted=[length_one(residual(v[edges],sub)) for v in deltas]
            values.append([(a-b)@t for a,b,t in (raw,paired,adjusted)])
        return np.array(values)


def profile_grams(coords):
    return [v@v.T for v in coords]


def gains(scores):
    # For the functional destination reverse the order of the two fits.
    return np.stack([scores[0,0]-scores[0,1],scores[1,1]-scores[1,0]])
