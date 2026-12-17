"""Mother bonds on a signed graph. No centering term, clamp, reference or phase correction."""
import numpy as np
from ..cell_selection.flow import response, cost, unit, require, TIMES
from .graph import ARMS,DENSE


def grid(graph):
    return TIMES+(128,256) if graph in DENSE else TIMES


def system(s,arm,batch):
    require(arm in ARMS,arm)
    n = len(s)
    degree = abs(s[0]).sum()
    require(np.all(abs(s).sum(1)==degree) and np.array_equal(s,s.T),"signed regular")
    i,j = np.where(np.triu(s,1))
    sign = s[i,j]
    weights = np.zeros((batch,n,n)) if arm=="local" else None
    signed = s.astype(float)

    def alignment(x):
        return sign*np.einsum("bei,bei->be",x[:,i],x[:,j])

    def field(x,k):
        if arm=="local":
            weights[:,i,j] = weights[:,j,i] = k*sign
            h = (weights@x)/degree
            c = alignment(x)
        else:
            sx = (signed@x)/degree
            h = k[:,:,None]*sx
            c = np.einsum("bni,bni->b",sx,x)[:,None]/n
        dx = h-np.einsum("bni,bni->bn",h,x)[:,:,None]*x
        dk = (response(k)*c-2*k/degree) if arm!="frozen" else np.zeros_like(k)
        return dx,dk

    def capital(x,k):
        return (k*alignment(x)-cost(k,degree)).sum(1)

    k0 = np.ones((batch,len(i) if arm=="local" else 1))
    return field,capital,k0


def run(s,x0,arm,steps=16,times=TIMES):
    x = x0.copy()
    field,capital,k = system(s,arm,len(x0))
    dt = 1/steps
    rows = []
    now = 0
    for end in times:
        require(end*steps==int(end*steps) and now<=end*steps,"clock")
        while now<end*steps:
            a,b = field(x,k)
            c,d = field(x+a*dt/2,k+b*dt/2)
            e,f = field(x+c*dt/2,k+d*dt/2)
            g,h = field(x+e*dt,k+f*dt)
            x = unit(x+(dt/6)*(a+2*c+2*e+g))
            k = k+(dt/6)*(b+2*d+2*f+h)
            require(k.min()>0 and k.max()<13,"positive bounded gains")
            now += 1
        rows.append((x.copy(),k.copy(),capital(x,k)))
    return dict(zip(("q","k","F"),(np.stack(v) for v in zip(*rows))))
