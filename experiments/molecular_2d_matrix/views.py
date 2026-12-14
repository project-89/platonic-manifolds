"""Text targets, language-free measurements and rigid fits. No LLM inference."""
import json
import numpy as np
from scipy.linalg import eigh, svd
from scipy.sparse import csr_matrix

from .graph import TASKS
from .prepare import SEED

WIDTHS = (64, 128, 256, 512, 1024)
PAIRS = (128, 768, 4096, 16384)


def unit(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms <= 1e-15) or not np.isfinite(norms).all():
        raise ValueError("Empty or nonfinite direction")
    return x/norms


def text_views(inp, atlas, bounds):
    with np.load(atlas) as a, np.load(inp/"tokens.npz") as h:
        token = a["z_spec_d1024"].astype("f")
        p = a["p1"]
        keys, offsets = h["keys"], h["offsets"]
    used = np.unique(keys)
    token[used] = np.hstack([unit(x) for x in np.hsplit(token[used],2)]) / np.float32(np.sqrt(2))
    weights = (1e-4/(1e-4+p[keys])).astype("f")
    counts = csr_matrix((weights, keys, offsets), shape=(len(offsets)-1,len(token)))
    counts.sum_duplicates()
    seed = np.random.default_rng(SEED+2)
    dictionary = unit(seed.standard_normal(token.shape,dtype="f"))
    def pool(x):
        result = np.empty((counts.shape[0],x.shape[1]),"f")
        for i in range(0,counts.shape[0],4096):
            sl = slice(i,i+4096)
            result[sl] = unit(counts[sl]@x)
        return result
    atlas_rows, random_rows = pool(token), pool(dictionary)
    texts = [json.loads(line)[2].lower() for line in (inp/"cohort.jsonl").read_text().splitlines()]
    tasks = {}
    for task in TASKS:
        tr, te = (slice(*bounds[task+"_"+k]) for k in ("train","test"))
        c = counts[te].astype(float)
        tok_gram = (c@c.T).toarray()
        lengths = np.sqrt(np.diag(tok_gram))
        tok_gram /= lengths[:,None]*lengths[None,:]
        vocab = {}
        rr, cc = [], []
        for i,s in enumerate(texts[te]):
            for j in range(len(s)-2):
                rr.append(i)
                cc.append(vocab.setdefault(s[j:j+3],len(vocab)))
        triples = csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(lengths),len(vocab)))
        char_gram = (triples@triples.T).toarray()
        length = np.maximum(1, np.sqrt(np.diag(char_gram)))
        char_gram /= length[:,None]*length[None,:]
        tasks[task] = dict(real=(atlas_rows[tr],atlas_rows[te]),
                           tokens=(random_rows[tr],random_rows[te]), nuisance=(tok_gram,char_gram))
    return tasks


def centered(g):
    g = np.array(g,dtype=float,copy=True)
    np.fill_diagonal(g, 0)
    n = len(g)
    a = g.sum(1)/(n-2)
    g -= a[:,None]+a[None,:]-a.sum()/(n-1)
    np.fill_diagonal(g,0)
    return g/np.linalg.norm(g)


def geometry(x,y,nuisance):
    """Held-out unit directions, no mapping or paired fit. Keep original CKA scale."""
    x,y = unit(x.astype(float)),unit(y.astype(float))
    gx,gy = x@x.T,y@y.T
    u,v = centered(gx).ravel(),centered(gy).ravel()
    basis = np.linalg.qr(np.column_stack([centered(a).ravel() for a in nuisance]))[0]
    overlap = (u@basis) @ (v@basis)
    gap = np.abs(gx-gy)
    np.fill_diagonal(gap,0)
    i,j = np.unravel_index(np.argmax(gap),gap.shape)
    return dict(cka=float(u@v), residual=float(u@v-overlap), overlap=float(overlap),
                rms=float(np.linalg.norm(gap)/np.sqrt(len(x)*(len(x)-1))),
                pair=[int(i),int(j)], inner_x=float(gx[i,j]), inner_y=float(gy[i,j]),
                gap=float(gap[i,j]), worst_error_floor=float(gap[i,j]/2))


def chart(train,queries,limit):
    """Training-only PCA, return projections and full centered query norms."""
    mu = train.mean(0, dtype=float)
    n, d = train.shape
    if n < d:
        a = train.astype(float)-mu
        vals, left = eigh(a@a.T,driver="evd")
        rank = int((vals > vals[-1]*1e-12).sum())
        take = slice(None,-min(rank,limit)-1,-1)
        basis = a.T @ (left[:,take]/np.sqrt(vals[take]))
    else:
        gram = np.zeros((d,d))
        for i in range(0,n,4096):
            a = train[i:i+4096]-mu
            gram += a.T@a
        vals, basis = eigh(gram, driver="evd")
        rank = int((vals > vals[-1]*1e-12).sum())
        basis = basis[:,::-1][:,:min(rank,limit)]
    if rank == 0:
        raise ValueError("Empty centered chart")
    q = queries-mu
    proj = np.empty((n,basis.shape[1]),"f")
    for i in range(0,n,4096):
        proj[i:i+4096] = (train[i:i+4096]-mu)@basis
    return proj,(q@basis).astype("f"),np.linalg.norm(q,axis=1,keepdims=True),rank


def rotate(x,y):
    # Procrustes in the retained coordinates, allowing reflections.
    u,s,vt = svd(x.T@y, full_matrices=False, lapack_driver="gesdd")
    return u@vt, float(s[-1]/s[0])


def score(a,b):
    """b is the projection of each fully normalized target, without renormalizing."""
    sim = a.astype(float) @ b.astype(float).T
    truth = sim.diagonal()
    dif = sim-truth[:,None]
    if not np.isfinite(sim).all():
        raise ValueError("Nonfinite score")
    return (dif>1e-10).sum(1), (np.abs(dif)<=1e-10).sum(1), truth.copy()
