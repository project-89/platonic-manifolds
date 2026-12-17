"""Unit quaternions on a simple regular graph. The solver sees no coordinates or spectral data."""
import numpy as np
from scipy.special import i0e, i1e, roots_legendre

TIMES = (0, .25, 1, 2, 4, 8, 16, 32, 64)
ARMS = ("live", "shared", "frozen")
MODES = ("free", "balanced", "opposed")
_nodes, _weights = roots_legendre(20)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def response(k):
    """I2(2k)/I1(2k) for positive k. Continue the ratio stably near zero."""
    small = k < .02
    z = np.maximum(k, .02)
    r = i0e(2*z)/i1e(2*z) - 1/z
    if small.any():
        # I2(2k)/I1(2k) = k / (2 + k^2/(3 + k^2/(4 + ...))).
        u = k[small]
        v = u*u
        r[small] = u/(2+v/(3+v/(4+v/(5+v/6))))
    return r


def cost(k, degree):
    """Integral of 2k/(degree*response(k)) from 1 to k."""
    if np.all(k == 1):
        return np.zeros_like(k)
    width = (k-1)/2
    s = 1 + width[..., None]*(_nodes+1)
    return width * ((2*s/(degree*response(s))) @ _weights)


def unit(x):
    return x/np.linalg.norm(x, axis=-1, keepdims=True)


def vector_field(adj, arm, mode, batch):
    n = len(adj)
    deg = int(adj[0].sum())
    require(np.all(adj.sum(1) == deg) and np.array_equal(adj, adj.T), "regular graph")
    i,j = np.where(np.triu(adj, 1))
    sign = -1 if mode == "opposed" else 1
    beta = deg/2 if mode == "balanced" else 0
    weighted = np.zeros((batch,n,n))
    a = adj.astype(float)
    require(arm in ARMS and mode in MODES, "protocol")

    def alignment(x):
        return sign*np.einsum("bei,bei->be", x[:,i], x[:,j])

    def rhs(x,k):
        if arm == "live":
            weighted[:,i,j] = weighted[:,j,i] = k
            h = (sign/deg)*(weighted @ x)
        else:
            h = (sign/deg)*k[:,:,None]*(a @ x)
        if beta:
            h -= beta*x.mean(1, keepdims=True)
        dx = h - np.einsum("bni,bni->bn", h,x)[:,:,None]*x
        if arm == "frozen":
            return dx, np.zeros_like(k)
        c = alignment(x)
        if arm == "shared":
            c = c.mean(1,keepdims=True)
        return dx, response(k)*c - (2/deg)*k

    def capital(x,k):
        c = alignment(x)
        return ((k*c - cost(k,deg)).sum(1)
                - (beta*n*deg/2)*(x.mean(1)**2).sum(1))
    return rhs, capital


def simulate(adj, x0, arm, mode, steps=16, times=TIMES):
    """Retraction after a classical RK4 step, with no target projections."""
    batch = len(x0)
    x = x0.copy()
    k = np.ones((batch, int(adj.sum()//2) if arm == "live" else 1))
    rhs, capital = vector_field(adj, arm, mode, batch)
    dt = 1/steps
    points = {int(t*steps) for t in times}
    require(all(int(t*steps)==t*steps for t in times), "time grid")
    out = []
    for tick in range(max(points)+1):
        if tick in points:
            out.append((x.copy(), k.copy(), capital(x,k)))
        if tick == max(points):
            break
        a,b = rhs(x,k)
        c,d = rhs(x+a*dt/2,k+b*dt/2)
        e,f = rhs(x+c*dt/2,k+d*dt/2)
        g,h = rhs(x+e*dt,k+f*dt)
        x = unit(x + (dt/6)*(a+2*c+2*e+g))
        k = k + (dt/6)*(b+2*d+2*f+h)
        require(k.min() > 0 and k.max() < 10, "bond range")
    return dict(zip(("x","k","capital"), (np.array(v) for v in zip(*out))))
