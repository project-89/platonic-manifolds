"""Correspondence-only reduction on fixed, independently fitted I5 charts."""
import numpy as np
from scipy.linalg import svd

if __package__:
    from experiments.molecular_2d_intervention.maps import _chart
else:
    from numerics import _chart

SEED = 891715
SIZES = (768, 384, 192, 96, 48, 24, 12, 6, 3, 2, 1)
PATHS = 24


def select(path, n):
    """Prefixes within a path are nested. A common permutation leaves 768 unchanged."""
    ix = np.random.default_rng(SEED + path).permutation(768)[:n] if n != 768 else np.arange(n)
    if n == 1:
        return ix, None
    rng = np.random.default_rng([SEED, path, n])
    while True:
        swap = rng.permutation(n)
        if np.all(swap != np.arange(n)):
            return ix, ix[swap]


def polar(x, y, q):
    """Partial polar factor. Null directions receive zero weight, never an SVD completion."""
    u, s, vt = svd(x.T @ y, full_matrices=False, lapack_driver="gesdd")
    rank = int((s > 1e-10*s[0]).sum())
    a = q @ u[:, :rank]
    length = np.linalg.norm(a, axis=1)
    z = (a @ vt[:rank]) if rank < x.shape[1] else q @ (u @ vt)
    pred = np.divide(z, length[:, None], out=np.zeros_like(z), where=length[:, None] > 1e-12)
    return pred, length, rank


def decoder_jobs():
    for n in SIZES:
        yield n, 0, False
        if n > 1:
            yield n, 0, True
        if n < 768:
            yield n, 1, False


def arm(n, path, shuffled):
    return f"{'shuffle' if shuffled else 'live'}_{n}_{path}"


def project(data, ref, states):
    """I5 interface. No target query states are read to build a patch."""
    target = ref.reshape(len(ref), -1)
    y, mu, basis = _chart(target)
    radius = np.linalg.norm(target-mu, axis=1).mean()
    shape = (len(states)//3, 3, *states.shape[1:])
    patches = {}
    for n, path, shuffled in decoder_jobs():
        ix, swap = select(path, n)
        pred, length, _ = polar(data["live_x"][ix], y[swap if shuffled else ix], data["live_q"])
        if np.any(length <= 1e-12):
            raise ValueError("Zero direction cannot be injected at fixed radius")
        patches[arm(n, path, shuffled)] = (mu + radius * (pred @ basis.T)).reshape(shape).astype(np.float32)
    patches["native"] = states.reshape(shape)
    patches["shared"] = np.repeat(patches["native"].mean(1, keepdims=True), 3, axis=1)
    return patches, mu


def geometry(patches, mu):
    def centered(values):
        z = values.reshape(len(values), 3, -1).astype(float) - mu
        return z / np.linalg.norm(z, axis=-1, keepdims=True)
    truth = centered(patches["native"]).swapaxes(-1, -2)
    return dict(scores=np.stack([centered(v) @ truth for v in patches.values()]))
