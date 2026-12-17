"""Post-lock finite checks on graph structure. No input to the settling law."""
import json
import numpy as np
from ..cell_selection.flow import require
from ..cell_reference.cell import vertices
from .graph import inputs


def cycles(s):
    # The difference of ordinary and signed walk counts is twice the
    # number with negative product. Fix the directed first edge.
    unsigned = abs(s)
    a,b = unsigned.copy(),s.copy()
    for length in range(2,6):
        counts = (unsigned*a-s*b)//2
        if counts.any():
            hits = counts[unsigned==1]
            return dict(shortest=length,through_directed_edge=[int(hits.min()),int(hits.max())])
        a,b = a@unsigned,b@s
    return dict(shortest=None,through_directed_edge=None)


def verify():
    data = inputs()
    x,y = (t[data["order"]] for t in vertices())
    a,p = data["plain"],data["p"]
    i = np.eye(len(a),dtype=np.int64)
    paths = np.linalg.matrix_power(a+i,4)
    require(np.array_equal(paths==0,i[p]) and ((a+i)@paths>0).all(),"opposite by distance")
    require(np.array_equal(x[p],-x) and np.array_equal(y[p],-y),"opposite by coordinates")
    require(not x.sum(0).any() and not y.sum(0).any(),"centering")
    # The smooth unit frame is (X+phi Y)/2. Use phi^2=phi+1.
    g,h = x@x.T+y@y.T, x@y.T+y@x.T+y@y.T
    require(np.array_equal(g.diagonal(),np.full(len(x),4)) and not h.diagonal().any(),"radius")
    for name,u,v in (("complement",1,6),("mirror",0,12)):
        s = data[name]
        require(np.array_equal(s@x,u*x+v*y) and np.array_equal(s@y,v*x+(u+v)*y),
                "eigenvalue u+v phi")
    s = data["mirror"]
    require(not (s*g).any() and np.array_equal(s*h,2*abs(s)),"equal signed alignment")
    flat = data["flat"]
    signs = np.where(np.arange(len(a))<p,1,-1)
    require(np.array_equal(flat,np.outer(signs,signs)*abs(flat)),"removable")
    checks = {key:cycles(data[key]) for key in ("flat","scramble","mirror","complete","complement")}
    require(checks["mirror"]["shortest"]==5 and checks["mirror"]["through_directed_edge"][0]>0,
            "negative pentagon through every edge")
    # Post-run witness only. Take the sign of the smooth frame's projection on
    # (1,4,16,64), resolving sign(a + sqrt(5)*b) by integer comparisons.
    direction = np.array([1,4,16,64],dtype=np.int64)
    a0,b0 = (2*x+y)@direction,y@direction
    require(np.all(a0*a0!=5*b0*b0),"no tie")
    h0 = np.sign(np.where(a0*a0>5*b0*b0,a0,b0))
    signed = s*np.outer(h0,h0)
    good,bad = (int((signed==value).sum()//2) for value in (1,-1))
    require((good,bad)==(1152,288),"four out of five")
    checks["line"] = dict(matched=good,opposed=bad)
    return checks


if __name__=="__main__":
    print(json.dumps(verify(),sort_keys=True,indent=2))
