"""Direct neighborhood comparison and training-only covariance directions."""
import numpy as np
from scipy.linalg import eigh, svd

from experiments.molecular_2d_subspace.geometry import normalized
from experiments.molecular_2d_multiview.geometry import matched
from .prepare import ASPECTS

RANKS=(1,2,4,8,16,32)
PRIMARY=4
SEED=891260
DRAWS=199
DESCRIPTORS=("MolWt","MolLogP","TPSA","NumHDonors","NumHAcceptors","NumRotatableBonds",
             "NumAromaticRings","NumAliphaticRings","FractionCSP3","HeavyAtomCount","BertzCT",
             "MolMR","QED","RingCount","NumHeteroatoms")


def profiles(grams,pairs=None):
    return {k:normalized(g) if pairs is None else matched(g,pairs) for k,g in grams.items()}


def agreement(t):
    out={}
    for a,b in (("chebi","ncit"),("cs","ns"),("cf","nf"),("cs","nf"),("cf","ns")):
        if a in t and b in t:
            out[a+"_"+b]=float(t[a]@t[b])
    if "cs_nf" in out:
        out["same_minus_cross"]=float((t["cs"]-t["cf"])@(t["ns"]-t["nf"])/2)
    return out


class Basis:
    """Thin SVD uses fit molecules only. Diagonalize X.T Y Y.T X in its row span."""
    def __init__(self,fit):
        self.mean=fit.mean(0)
        u,d,vt=svd(fit-self.mean,full_matrices=False)
        nz=d>d[0]*1e-11
        self.coords=u[:,nz]*d[nz]
        self.right=vt[nz].T

    def directions(self,gram,k,order=None):
        x=self.coords
        if order is not None:
            gram=gram[np.ix_(order,order)]
        # X is centered, so left/right multiplication by H on G has no effect.
        vals,u=eigh(x.T@gram@x,driver="evd")
        if len(vals)<k or vals[-k]<=vals[-1]*1e-12:
            raise ValueError("Insufficient covariance rank")
        return self.right@u[:,::-1][:,:k],np.sqrt(vals[::-1][:k])

    def frames(self,train,k,order=None):
        return {a:self.directions(train[a],k,order)[0] for a in ASPECTS}


def overlap(u,v):
    return float(np.sum((u.T@v)**2)/u.shape[1])


def compare(frames,k):
    u={a:x[:,:k] for a,x in frames.items()}
    return {a+"_"+b:overlap(u[a],u[b]) for i,a in enumerate(ASPECTS) for b in ASPECTS[i+1:]}


def project(x,frames):
    return {a:x@u for a,u in frames.items()}


def transfer(z,targets,k,pairs=None):
    """Keep each text target fixed and switch which topic supplied the molecular axes."""
    pred={a:v[:,:k]@v[:,:k].T for a,v in z.items()}
    prof=profiles(pred,pairs)
    scores={}
    for aspect in ("s","f"):
        if "c"+aspect not in targets:
            continue
        for which in ("s","f"):
            values=[float(prof[a+which]@targets[b+aspect]) for a,b in (("c","n"),("n","c"))]
            scores[which+"_to_"+aspect]=dict(chebi_to_ncit=values[0],ncit_to_chebi=values[1],
                                               mean=sum(values)/2)
        other="s" if aspect=="f" else "f"
        scores["gain_"+aspect]=scores[aspect+"_to_"+aspect]["mean"]-scores[other+"_to_"+aspect]["mean"]
    return scores


def corr(x,y):
    x=x-x.mean(0)
    y=y-y.mean(0)
    return x.T@y/np.maximum(np.outer(np.linalg.norm(x,axis=0),np.linalg.norm(y,axis=0)),1e-15)


def associations(fit,held,desc,other,targets):
    out={}
    for field,x in fit.items():
        correlations=corr(x[:,:PRIMARY],desc)
        test=corr(held[field][:,:PRIMARY],other)
        lookup=("n" if field[0]=="c" else "c")
        axes=[]
        for i,row in enumerate(correlations):
            j=int(np.argmax(np.abs(row)))
            sign=float(np.sign(row[j]))
            v=held[field][:,i]
            g=normalized(np.outer(v,v))
            axes.append(dict(axis=i+1,descriptor=DESCRIPTORS[j],orientation=sign,
                             fit_r=float(sign*row[j]),held_r=float(sign*test[i,j]),
                             structural=float(g@targets[lookup+"s"]),
                             functional=float(g@targets[lookup+"f"])))
        out[field]=axes
    return out
