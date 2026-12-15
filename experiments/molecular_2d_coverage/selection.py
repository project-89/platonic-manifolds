"""Select reference indices before any language vector or held-out structure is used."""
import numpy as np

from experiments.molecular_2d_anchors.projection import PATHS, SIZES, select


def squared(a):
    return np.einsum("ij,ij->i", a, a)


def tanimoto(x, y):
    # Historical features store normalized binary Morgan vectors.
    left, right = (x > 0).astype(float), (y > 0).astype(float)
    common = left @ right.T
    return common / (left.sum(1)[:, None] + right.sum(1) - common)


def span_path(x, count):
    """Maximize the decrease in mean squared residual at each step."""
    residual = x.copy()
    basis = np.empty((count, x.shape[1]))
    covariance = x.T @ x / len(x)
    chosen = []
    for i in range(count):
        length2 = squared(residual)
        score = np.einsum("ij,ij->i", residual @ covariance, residual)
        score = np.divide(score, length2, out=np.full(len(x), -np.inf), where=length2 > 1e-10)
        j = score.argmax()
        if not np.isfinite(score[j]):
            raise ValueError("Source span saturated")
        v = residual[j].copy()
        v -= (v @ basis[:i].T) @ basis[:i]
        basis[i] = v / np.linalg.norm(v)
        residual -= np.outer(residual @ basis[i], basis[i])
        chosen.append(j)
    return np.array(chosen)


def exchange_gains(x, ix):
    """Mean covered energy change for every incoming row and outgoing slot."""
    b = x[ix]
    q, r = np.linalg.qr(b.T)
    # Row j of the normalized dual basis is the direction lost on deleting j.
    dual = np.linalg.solve(r, q.T)
    u = dual / np.linalg.norm(dual, axis=1, keepdims=True)
    v = x - (x @ q) @ q.T
    d = x @ u.T  # replacement residual is v_i + d_ij * u_j
    cov = x.T @ x / len(x)
    loss = np.einsum("ij,ij->i", u @ cov, u)
    mv = v @ cov
    vv = squared(v)[:, None]
    net = np.einsum("ij,ij->i", mv, v)[:, None] - vv * loss + 2*d*(mv @ u.T)
    norm = vv + d*d
    result = np.divide(net, norm, out=np.full_like(net, -np.inf), where=norm > 1e-10)
    result[ix] = -np.inf
    return result


def improve(x, ix):
    ix = ix.copy()
    history = []
    for step in range(65):
        gains = exchange_gains(x, ix)
        i, j = np.unravel_index(gains.argmax(), gains.shape)
        if gains[i,j] <= 1e-10 or step == 64:
            return ix, dict(swaps=history, best_remaining=float(gains[i,j]))
        history.append([int(ix[j]), int(i), float(gains[i,j])])
        ix[j] = i


def volume_path(x, count):
    """Greedy log det(I + sum xxᵀ), via the rank-one inverse update."""
    g = x @ x.T
    chosen = []
    for _ in range(count):
        score = g.diagonal().copy()
        score[chosen] = -np.inf
        j = score.argmax()
        g -= np.outer(g[:,j], g[:,j]) / (1 + score[j])
        chosen.append(j)
    return np.array(chosen)


def nearest_path(similarities, count):
    """Greedy facility location with an empty-set similarity of −1."""
    best = np.full(len(similarities), -1.)
    chosen = []
    for _ in range(count):
        score = np.maximum(similarities - best[:,None], 0).sum(0)
        score[chosen] = -np.inf
        j = score.argmax()
        best = np.maximum(best, similarities[:,j])
        chosen.append(j)
    return np.array(chosen)


def design(x, fp):
    np.testing.assert_allclose(squared(x), 1, atol=1e-12)
    paths = dict(span=span_path(x,192), volume=volume_path(x,384),
                 local=nearest_path(x @ x.T,384), ecfp=nearest_path(tanimoto(fp,fp),384))
    sets = {f"{key}_{n}": path[:n] for key,path in paths.items() for n in SIZES if n <= len(path)}
    sets["exchange_96"], log = improve(x, paths["span"][:96])
    sets["full_768"] = np.arange(768)
    traces = {"exchange_96": log}
    for j in range(PATHS):
        pool = np.sort(select(j,576)[0])
        part = x[pool]
        key = f"subset{j:02}_96"
        ix, traces[key] = improve(part, span_path(part,96))
        sets[key] = pool[ix]
        traces[key]["pool"] = pool.tolist()  # swaps use local indices in this sorted pool
    for key, ix in sets.items():
        if len(np.unique(ix)) != int(key.split("_")[1]) or ix.min() < 0 or ix.max() >= 768:
            raise ValueError(key)
    return dict(indices={k:v.tolist() for k,v in sets.items()}, optimization=traces)
