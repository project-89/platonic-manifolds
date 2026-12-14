"""Train-only orthogonal charts with identical coordinates on both legs."""
import numpy as np
from scipy.linalg import orthogonal_procrustes

from .language import unit

LLM = ("q10", "q14", "bio")
BRIDGE = "1b_768"
PRIMARY = (*LLM, BRIDGE, "cc512", "random")
EXTRA = ("20m_768", "1b_64", "1b_256", "scrambled")


def project(train, test):
    """Same centered SVD as zero_nn.procrustes, cached across requested ranks."""
    mu = train.mean(0, keepdims=True)
    x = train - mu
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    rank = int(np.sum(s > max(x.shape) * np.finfo(float).eps * s[0]))
    return x @ vt.T, (test - mu) @ vt.T, rank


def frame(fit, width):
    a, b, _ = fit
    return unit(a[:, :width]), unit(b[:, :width])


def rotate(a, b):
    return orthogonal_procrustes(a, b)[0]


def score(predicted, target, ij, *, retrieval=True):
    """Save pair outcomes, diagonal cosines and numbers strictly above and tied."""
    s = predicted @ target.T
    if not np.isfinite(s).all():
        raise ValueError("Nonfinite cosine")
    diag = s.diagonal()
    i, j = ij
    gap = diag[i] + diag[j] - s[i, j] - s[j, i]
    wins = (49 + (gap > 1e-12) - (gap < -1e-12)).astype(np.uint8)
    result = dict(swaps=wins.tobytes().decode("ascii"), cos=diag.round(7).tolist())
    if retrieval:
        delta = s - diag[:, None]
        result.update(ahead=(delta > 1e-12).sum(1).tolist(),
                      tied=(np.abs(delta) <= 1e-12).sum(1).tolist())
    return result


class Alignment:
    """A single fold and draw. No transformations depend on the held-out rows."""
    def __init__(self, targets, tr, te, ij, mech_id, seed):
        self.tr, self.te, self.ij = tr, te, ij
        self.targets = targets
        self.mi = np.flatnonzero(mech_id[te] >= 0)
        local = np.full(len(te), -1)
        local[self.mi] = np.arange(len(self.mi))
        i, j = ij
        keep = (local[i] >= 0) & (local[j] >= 0) & (mech_id[te[i]] != mech_id[te[j]])
        self.mij = local[i[keep]], local[j[keep]]
        self.mtr = mech_id[tr] >= 0
        self.fits, self.rotations, self.records = {}, {}, {}
        self.seed = seed

    def fit(self, key, m):
        if (key, m) not in self.fits:
            ref, query = self.tr[:m], self.te
            if key.startswith("mech"):
                ref, query = ref[self.mtr[:m]], query[self.mi]
            self.fits[key, m] = project(self.targets[key][ref], self.targets[key][query])
        return self.fits[key, m]

    def measure(self, code, x, q, m, widths, *, controls=False, shuffled=False):
        # Centre and choose PCA axes once on the paired training subset.
        source = project(x[:m], q)
        selected = self.mtr[:m]
        subset = project(x[:m][selected], q[self.mi])
        shuffle = np.random.default_rng(self.seed).permutation(m)
        for r in sorted(set(widths)):
            key = f"{code}/{m}/{r}"
            a, b = frame(source, r)
            for target in PRIMARY + (EXTRA if controls else ()):
                target_fit = self.fit(target, m)
                if r > target_fit[2]:
                    continue  # 64D/256D text views cannot support wider maps
                c, d = frame(target_fit, r)
                rot = rotate(a, c)
                self.save(key + "/" + target, b @ rot, d, self.ij, source[2], r)
                if shuffled:
                    self.save(key + "/shuffle_" + target, b @ rotate(a, c[shuffle]),
                              d, self.ij, source[2], r)
                if target == BRIDGE:
                    for model in LLM:
                        # Exactly the same PCA frames as the direct alignment.
                        e, f = frame(self.fit(model, m), r)
                        k = model, m, r
                        if k not in self.rotations:
                            self.rotations[k] = rotate(c, e)
                        self.save(key + "/via_" + model, b @ rot @ self.rotations[k],
                                  f, self.ij, source[2], r)
            # Some drugs lack curation and several share a phrase set.
            # Fix mechanism width at min(r,64), further limited by text rank.
            mr = min(r, 64, self.fit("mech", m)[2], self.fit("mech_random", m)[2])
            u, v = frame(subset, mr)
            for target in ("mech", "mech_random"):
                c, d = frame(self.fit(target, m), mr)
                self.save(key + "/" + target, v @ rotate(u, c), d, self.mij,
                          subset[2], mr, retrieval=False)

    def text_controls(self, m, widths):
        """Test whether the language leg works on these particular names."""
        for r in widths:
            for t in (BRIDGE, "cc512", "random", "20m_768", "1b_64", "1b_256"):
                x = self.fit(t, m)
                if r > x[2]:
                    continue
                a, b = frame(x, r)
                for model in LLM:
                    c, d = frame(self.fit(model, m), r)
                    self.save(f"text/{t}/{m}/{r}/{model}", b @ rotate(a, c),
                              d, self.ij, x[2], r)

    def save(self, key, predicted, target, ij, rank, r, retrieval=True):
        if key in self.records:
            raise ValueError("Duplicate cell")
        self.records[key] = dict(source_rank=rank, width=r,
                                 **score(predicted, target, ij, retrieval=retrieval))
