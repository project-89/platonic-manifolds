"""Post-hoc identity/smoothness, distance-decay, and sample-size-matched controls for R-J3.

Archived verbatim from the independent post-audit diagnostic pass (Claude Opus 5.5)
that tested whether the surviving DEC/DEC2-ORTH '+1' operator signal in R-J3 reflects
a genuine linear stepping operator or smoothness along a shared number curve (A_+1 ≈ I).

Usage:
    python3 experiments/geometry_of_number/llm_operator_bridge_dev/posthoc_identity_smoothness_control.py \\
        <path-to-rj3_confirm_201_999-cache>
"""
import sys, itertools, numpy as np
sys.path.insert(0,'.')
from pathlib import Path
from experiments.geometry_of_number.llm_operator_bridge.operators import *
from experiments.geometry_of_number.llm_operator_bridge.extract_extra import CONFIRMATORY_SIX_MODELS as M
D=Path(sys.argv[1]); ns=np.arange(201,1000)
p=np.random.default_rng(2500).permutation(799); tr,te=np.sort(p[:480]),np.sort(p[480:])
Z={}
for s in M:
    t=s['tag']; d=np.load(D/f'{t}_confirm_201_999.npz'); assert (d['integers']==ns).all()
    X=d['H_p_integer'][2].astype(float); tl=d['tok_len_p_integer'].astype(int)
    for c in ('dec','dec2'):
        Q=(build_decimal_basis if c=='dec' else build_decimal_pair10_basis)(ns,tl)
        a,b=residualize_train_only(X,Q,tr,te); mu=a.mean(0,keepdims=True)
        a,b=top_k_pca_gram(a-mu,b-mu,16); Z[t,c]=(unit_rows(a),unit_rows(b))
def edges(f,idx):
    pos={int(ns[i]):j for j,i in enumerate(idx)}
    e=[(j,pos[f(int(ns[i]))]) for j,i in enumerate(idx) if f(int(ns[i])) in pos]
    return np.array(e).T
F={'+1':lambda n:n+1,'+2':lambda n:n+2,'+3':lambda n:n+3,'+7':lambda n:n+7,'+10':lambda n:n+10,'+37':lambda n:n+37,'x2':lambda n:2*n}
rng=np.random.default_rng(7)
R=[]
for r in range(20):
    q=rng.permutation(ns); mp=dict(zip(ns.tolist(),q.tolist())); R.append(lambda n,mp=mp:mp.get(n))
cos=lambda A,B:float((A*B).sum()/np.linalg.norm(A)/np.linalg.norm(B))
for c in ('dec','dec2'):
    print('=====',c); print('within-model held-out: fitted operator / do-nothing')
    for s in M:
        a,b=Z[s['tag'],c]; o=[]
        for k in ('+1','+2','+7','+10','x2'):
            e=edges(F[k],tr);h=edges(F[k],te);A=fit_ridge_operator(a[e[0]],a[e[1]])
            o.append(f"{k} {np.mean(np.sum(unit_rows(b[h[0]]@A)*b[h[1]],1)):.3f}/{np.mean(np.sum(b[h[0]]*b[h[1]],1)):.3f}")
        print(f"{s['tag']:18}",'  '.join(o))
    pairs=list(itertools.combinations([s['tag'] for s in M],2)); QQ={x:orthogonal_procrustes(Z[x[0],c][0],Z[x[1],c][0])[0] for x in pairs}
    def conj(e):
        v=[]
        for x in pairs:
            a,b,Q=Z[x[0],c][0],Z[x[1],c][0],QQ[x]
            v.append(cos(Q.T@fit_ridge_operator(a[e[0]],a[e[1]])@Q,fit_ridge_operator(b[e[0]],b[e[1]])))
        return np.array(v)
    print('cross-model conjugation cosine, mean over 15 pairs (min)')
    for k,f in F.items():
        e=edges(f,tr); v=conj(e); print(f'  {k:5} n={e.shape[1]} {v.mean():.3f} ({v.min():.3f})')
    v=np.array([conj(edges(f,tr)) for f in R]); print(f'  random shared relabelling n~{edges(R[0],tr).shape[1]}: {v.mean():.3f}, range of 20 means {v.mean(1).min():.3f}..{v.mean(1).max():.3f}')
    nx=edges(F['x2'],tr).shape[1]; e=edges(F['+1'],tr)
    w=np.array([conj(e[:,rng.choice(e.shape[1],nx,False)]) for _ in range(20)]); print(f'  +1 subsampled to n={nx}: {w.mean():.3f}, {w.mean(1).min():.3f}..{w.mean(1).max():.3f}')
    w=np.array([conj(edges(f,tr)[:,:nx]) for f in R]); print(f'  random relabelling n={nx}: {w.mean():.3f}, {w.mean(1).min():.3f}..{w.mean(1).max():.3f}')
