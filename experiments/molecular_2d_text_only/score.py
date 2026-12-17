"""L10. Compare the same text in every fixed table without molecule inputs."""
import csv
import json
from pathlib import Path
import platform
import sys

import numpy as np

from .pack import (BANKS, HERE, L9, OLD, PINS, SETS, TERMS, TIER, clean,
                   digest, save, seal, verify)

SEEDS = tuple(range(892000, 892032))
TOL = 1e-10
FAMILIES = ("a1 a3 b1 b5 c1 c4", "a2 a4 b2 b4 c2 c5", "a5 b3 c3")
FAMILY = {key: i for i, group in enumerate(FAMILIES) for key in group.split()}
SUPPORT = [[j for j, y in enumerate(SETS) if x[0] != y[0] and FAMILY[x] != FAMILY[y]]
           for x in SETS]


def unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    assert np.isfinite(n).all() and n.min() > 1e-12
    return x / n


def table(code):
    assert code.shape[1] == 4096
    return np.hstack([unit(h.astype(float)) for h in np.hsplit(code, 2)]) / np.sqrt(2)


def centered(x):
    return unit(x - x.mean(axis=1, keepdims=True))


def prototypes(x):
    return unit(np.stack([x[take].mean(axis=0) for take in SUPPORT]))


def compare(q, y):
    # Rows are queries. Columns are candidates. One frame broadcasts over many.
    s = q @ y.swapaxes(-2, -1)
    i, j = np.triu_indices(s.shape[-1], 1)
    u, v = q[:, i] - q[:, j], y[:, i] - y[:, j]
    np.testing.assert_allclose((u*v).sum(-1), s[:, i, i] + s[:, j, j] -
                               s[:, i, j] - s[:, j, i], atol=1e-12, rtol=0)
    return s, (unit(u)*unit(v)).sum(-1)


def score(x, setup):
    x = unit(x)
    blocks, idx = {}, 0
    for key in setup["order"]:
        end = idx + len(setup["blocks"][key])
        k = 2 if key == "binary" else 3
        blocks[key] = x[idx:end].reshape(-1, k, x.shape[1])
        idx = end
    assert idx == len(x) == 83
    q, y, bare = (blocks[k] for k in ("familiar", "fresh", "bare"))
    views = dict(primary=(q, y), bare=(bare, y), centered=(centered(q), centered(y)),
                 centroid=(prototypes(y), y), binary=(bare[:, [0, 2]], blocks["binary"]))
    views.update({k: (q, blocks[k]) for k in ("control", "prior", "example")})
    result = {}
    for key, (a, b) in views.items():
        result[key], result[key + "_direction"] = compare(a, b)
    return result


def prior_check():
    src = L9/"analysis/cosines.csv"
    assert digest(src) == PINS["cosines"]
    with src.open() as f:
        data = {(r["key"], r["wording"], r["sites"]): float(r["cosine"])
                for r in csv.DictReader(f) if r["layer"] == "full"}
    return {k: np.array([[data[k, word, site] for site in ("2-3", "2-4", "3-4")]
                         for word in OLD]) for k in BANKS}


def main(pack, out):
    commit = clean()
    verify(pack)
    lock = json.loads((pack/"lock.json").read_bytes())
    for k, file in (("protocol", "PROTOCOL.md"), ("prompts", "prompts.json"),
                    ("screen", "screen.json")):
        assert lock[k] == digest(HERE/file)
    setup = json.loads((pack/"setup.json").read_bytes())
    with np.load(pack/"weights.npz") as data:
        weights = data["weights"]
    assert weights.shape == (83, setup["vocabulary"])
    expected = prior_check()
    out.mkdir()
    save(out/"lock.json", dict(tier=TIER, commit=commit, protocol=lock["protocol"],
         pack=digest(pack/"manifest.json"), terms=TERMS, banks=BANKS, frames=SETS,
         support=SUPPORT, families=FAMILIES, tolerance=TOL, random=SEEDS,
         python=platform.python_version(), numpy=np.__version__))
    errors = {}

    def write(key, x):
        result = score(x, setup)
        np.savez_compressed(out/(key+".npz"), **result)
        if key in expected:
            err = np.abs(result["prior_direction"] - expected[key]).max()
            assert err <= TOL, (key, err)
            errors[key] = float(err)

    write("counts", weights)
    for key in BANKS:
        with np.load(pack/(key+".npz")) as src:
            write(key, weights @ table(src["code"]))
    for seed in SEEDS:
        code = np.random.default_rng(seed).standard_normal((weights.shape[1], 4096))
        write(f"random_{seed}", weights @ table(code))
    save(out/"setup.json", dict(tier=TIER, pre_run_bundle_sha256=digest(out/"lock.json"),
                               prior_max_error=errors))
    seal(out)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
