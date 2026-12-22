"""Post-hoc vertex-disjoint Weyl-split identity & mean-target baseline control for R-J3.

Archived verbatim from the independent post-audit diagnostic pass (Claude Opus 5.5)
comparing the Ridge-fitted '+1' operator on R-J3's exact vertex-disjoint split against
the do-nothing identity baseline (A = I) and constant train-target mean baseline.

Usage:
    python3 experiments/geometry_of_number/llm_operator_bridge_dev/posthoc_plus1_identity_split_control.py \\
        <path-to-rj3_confirm_201_999-cache>
"""
import sys, numpy as np
sys.path.insert(0,'.')
from pathlib import Path
from experiments.geometry_of_number.llm_operator_bridge.operators import *
from experiments.geometry_of_number.llm_operator_bridge.extract_extra import CONFIRMATORY_SIX_MODELS as M
D=Path(sys.argv[1]); ns=np.arange(201,1000); tr,te,_=build_vertex_disjoint_weyl_split(ns)
for c in ('raw','dec','dec2'):
  print(c,'held-out +1: fitted / do-nothing / constant mean-of-train-targets')
  for s in M:
    t=s['tag']; d=np.load(D/f'{t}_confirm_201_999.npz'); X=d['H_p_integer'][2].astype(float); tl=d['tok_len_p_integer'].astype(int)
    if c=='raw': a,b=X[tr],X[te]
    else: a,b=residualize_train_only(X,(build_decimal_basis if c=='dec' else build_decimal_pair10_basis)(ns,tl),tr,te)
    mu=a.mean(0,keepdims=True); a,b=top_k_pca_gram(a-mu,b-mu,16); a,b=unit_rows(a),unit_rows(b)
    e=extract_op_pairs(ns[tr],'+1');h=extract_op_pairs(ns[te],'+1');A=fit_ridge_operator(a[e[0]],a[e[1]])
    m=unit_rows(a[e[1]].mean(0,keepdims=True))
    print(f"  {t:18} {np.mean(np.sum(unit_rows(b[h[0]]@A)*b[h[1]],1)):.3f} / {np.mean(np.sum(b[h[0]]*b[h[1]],1)):.3f} / {np.mean(b[h[1]]@m.T):.3f}")
