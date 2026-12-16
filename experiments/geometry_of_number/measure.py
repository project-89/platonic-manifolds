"""Language distances and plastic star probes. Every comparison uses untouched input rows."""
from pathlib import Path
import json
import resource
import sys
import time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import i0e,i1e

from .setup import HERE,OUT,START,STOP,VIEWS,TIER,SEED,clean,inputs,require,sha,write

K = 25
STEPS = 16
DT = .125
NREP = 8
ARMS = ("direct","live","frozen","reassigned","overlap","permuted")
GROUPS = ("both","plain","rest")


def unit(x):
    length = np.linalg.norm(x,axis=-1,keepdims=True)
    require(np.min(length)>1e-12,"Empty direction")
    return x/length


def validate(table,lengths):
    sets = [np.array(table["panels"][k]) for k in GROUPS]
    require([len(s) for s in sets]==[26,24,16],"Panel count")
    r = np.vstack(sets)
    require(r.min()>=START and r.max()<STOP and np.unique(r).size==r.size,"Reused identity")
    right = np.roll(r,-1,axis=1)
    gaps = abs(right-r)
    require(np.array_equal(np.sort(gaps[:,::2]),np.sort(gaps[:,1::2])),"Unequal gaps")
    g = np.gcd(r,right)
    require((g[:,::2]>=7).all() and (np.gcd(g[:,::2],30)==1).all()
            and (g[:,1::2]==1).all(),"Wrong factor contrast")
    require((lengths[0,r[:50]-START]==1).all() and (lengths[1,r[:26]-START]==1).all(),
            "Token split")
    t = np.array(table["cases"])
    require((t>=START).all() and (t<STOP).all() and (abs(t[:,:,1]-t[:,:,0])==10).all()
            and (abs(t[:,:,2]-t[:,:,0])==20).all(),"Triplet distance")
    require((t[:,0,0]//100!=t[:,0,1]//100).all() and
            (t[:,:,0]//100==t[:,:,2]//100).all() and
            (t[:,1,0]//100==t[:,1,1]//100).all(),"Boundary")
    return r-START,t-START


def codebooks(data):
    z = data["vectors"].astype(float)
    z = unit(z.reshape(len(z),2,-1)).reshape(z.shape)/np.sqrt(2.)
    yield z
    order = np.argsort(data["p"],kind="stable")
    for s in range(NREP):
        rng = np.random.default_rng(SEED+1+s)
        idx = np.arange(len(order))
        for start in range(0,len(order),32):
            g = order[start:start+32]
            idx[g] = rng.permutation(g)
        yield z[idx]


def count_matrices(data):
    ids = data["indices"]
    lengths = data["lengths"]
    weights = 1e-4/(1e-4+data["p"][ids])
    all_x = csr_matrix((weights,ids,np.r_[0,lengths.ravel().cumsum()]),
                       shape=(lengths.size,len(data["p"])))
    all_x.sum_duplicates()
    n = lengths.shape[1]
    for j in range(len(VIEWS)):
        yield all_x[j*n:(j+1)*n]


def star(z,seed):
    """Each query is a unit vector coupled to a fixed bath of its nearest neighbors."""
    rng = np.random.default_rng(seed)
    g = z@z.T
    np.fill_diagonal(g,-np.inf)
    # Resolve exact score ties by an ID permutation independent of arithmetic.
    ids = rng.permutation(len(z))
    neighbors = ids[np.argsort(-g[:,ids],axis=1,kind="stable")[:,:K]]
    np.fill_diagonal(g,1.)
    local = g[neighbors[:,:,None],neighbors[:,None,:]]
    weights = np.ones_like(neighbors,dtype=float)
    energy = []
    movement = []

    def field(k):
        return np.log(i0e(k))+k

    def read(k):
        pointer = np.arange(len(k)+1)*K
        m = csr_matrix((field(k).ravel(),neighbors.ravel(),pointer),shape=g.shape)
        return unit(m@z)

    frozen = read(weights)
    for tick in range(STEPS+1):
        u = field(weights)
        v = np.einsum("ijk,ik->ij",local,u)
        norm = np.sqrt((u*v).sum(1,keepdims=True))
        require(norm.min()>1e-12,"Degenerate star")
        c = v/norm
        energy.append((u*c-weights**2/K).sum(1))
        if tick<STEPS:
            delta = DT*(c*i1e(weights)/i0e(weights)-2*weights/K)
            weights += delta
            movement.append(np.linalg.norm(delta,axis=1))
    require(weights.min()>0 and np.min(np.std(weights,axis=1))>0,"No selective motion")
    live = read(weights)
    np.testing.assert_allclose(read(np.broadcast_to(weights.mean(1,keepdims=True),weights.shape)),
                               frozen,atol=1e-11,rtol=0)
    order = rng.permuted(np.broadcast_to(np.arange(K),weights.shape),axis=1)
    shuffled = np.take_along_axis(weights,order,axis=1)
    restored = np.take_along_axis(shuffled,order.argsort(1),axis=1)
    np.testing.assert_array_equal(read(restored),live)
    trace = dict(neighbors=neighbors,weights=weights,order=order,capital=np.array(energy),
                 movement=np.array(movement))
    return (live,frozen,read(shuffled)),trace


def nuisance(data,view,counts,ring):
    # Fit on edges among non-panel identities only. No factor labels or ring values used.
    bank = np.setdiff1d(np.arange(STOP-START),ring.ravel())
    i,j = np.triu_indices(len(bank),1)
    l,r = bank[i],bank[j]
    ids = np.arange(START,STOP)
    digits = (ids[:,None]//np.array([100,10,1]))%10
    count = data["lengths"][view]
    freq = np.log(data["p"])[data["indices"]]
    cuts = np.r_[0,data["lengths"].ravel().cumsum()]
    f = np.add.reduceat(freq,cuts[:-1]).reshape(data["lengths"].shape)[view]/count
    overlap = unit(counts.toarray())
    token_gram = overlap@overlap.T

    def features(a,b):
        x,y = ids[a],ids[b]
        scale = abs(np.log(x)-np.log(y))
        diff = abs(x-y)/100
        match = (digits[a]==digits[b]).T
        return np.column_stack([np.ones(len(x)),scale,scale**2,diff,diff**2,np.log(diff),
            x+y,abs(f[a]-f[b]),(f[a]-f[b])**2,f[a]*f[b],abs(count[a]-count[b]),
            *match,match.sum(0)**2,token_gram[a,b]])

    cal = features(l,r)
    test = features(ring.ravel(),np.roll(ring,-1,axis=1).ravel())
    # Linear predictions for all test edges from a single QR/SVD solve per view.
    return l,r,cal,test,token_gram


def evaluate(gram,ring,t):
    return (gram[ring,np.roll(ring,-1,axis=1)],
            gram[t[:,:,0],t[:,:,1]]-gram[t[:,:,0],t[:,:,2]])


def run(dest):
    start = time.perf_counter()
    stamp = clean()
    table,data = inputs(OUT/"inputs")
    ring,t = validate(table,data["lengths"])
    dest.mkdir()
    write(dest/"pre.json",dict(tier=TIER,commit=stamp,protocol=sha(HERE/"PROTOCOL.md"),
          source=sha(OUT/"inputs/lock.json"),arms=ARMS,views=VIEWS,seed=SEED,
          steps=STEPS,dt=DT,k=K,permutations=NREP,numpy=np.__version__))
    books = list(codebooks(data))
    for v,(name,x) in enumerate(zip(VIEWS,count_matrices(data))):
        z = unit(x@books[0])
        (live,frozen,reassigned),trace = star(z,SEED+20+v)
        l,r,cal,test,token_gram = nuisance(data,v,x,ring)
        scores = []
        for y in (z,live,frozen,reassigned,None,*(unit(x@b) for b in books[1:])):
            g = token_gram if y is None else y@y.T
            edges,margins = evaluate(g,ring,t)
            scores.append((edges,margins,g[l,r]))
        edge,margin,train = map(np.stack,zip(*scores))
        coef = np.linalg.lstsq(cal,train.T,rcond=1e-10)[0]
        pred = (test@coef).T.reshape(edge.shape)
        saved = dict(edges=edge,margins=margin,prediction=pred,coefficients=coef,**trace)
        require(all(np.isfinite(a).all() for a in saved.values()),"Nonfinite")
        np.savez_compressed(dest/(name+".npz"),**saved)
    write(dest/"lock.json",dict(pre_run_bundle_sha256=sha(dest/"pre.json"),
          files={p.name:sha(p) for p in sorted(dest.glob("*.npz"))}))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(dict(peak_rss_bytes=rss if sys.platform=="darwin" else rss*1024,
        seconds=time.perf_counter()-start,digest=sha(dest/"lock.json"))))


if __name__=="__main__":
    run(Path(sys.argv[1]))
