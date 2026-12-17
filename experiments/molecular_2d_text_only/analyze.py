"""Recompute all L10 decisions from the individual query-by-candidate cosines."""
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np

from .pack import BANKS, CUES, DOMAINS, SETS, TERMS, TIER, digest, save, seal, verify
from .score import SEEDS, TOL

VIEWS = dict(primary=15, control=1, bare=15, centered=15, centroid=15, prior=8,
             example=1, binary=1)


def wins(x):
    return (x > TOL) + 0.5 * (np.abs(x) <= TOL)


def individual(s):
    # Discard the half-credit comparison of each candidate with itself.
    diag = s.diagonal(axis1=-2, axis2=-1)
    return (wins(diag[..., None] - s).sum(-1) - 0.5) / (s.shape[-1] - 1)


def top(x):
    mask = (x.max(-1, keepdims=True) - x) <= TOL
    return mask / mask.sum(-1, keepdims=True)


def summary(s, direction):
    # Axes are table, frame, query, definition. Keep each table equally weighted.
    k = s.shape[-1]
    perms = list(permutations(range(k)))
    i, j = np.triu_indices(k, 1)
    a = individual(s)
    paired = wins(s[..., i, i] + s[..., j, j] - s[..., i, j] - s[..., j, i])
    mapping = [float(individual(s[..., list(p)]).mean()) for p in perms]
    assert abs(np.mean(mapping) - 0.5) < 1e-14
    totals = np.stack([s[..., range(k), list(p)].sum(-1) for p in perms], -1)
    labels = TERMS if k == 3 else ("ortho", "para")
    pairs = [labels[u]+"-"+labels[v] for u, v in zip(i, j)]
    answer = dict(individual=float(a.mean()), by_term=dict(zip(labels, a.mean((0, 1)).tolist())),
        paired=float(paired.mean()), by_pair=dict(zip(pairs, paired.mean((0, 1)).tolist())),
        direction=float(direction.mean()), by_direction=dict(zip(pairs, direction.mean((0, 1)).tolist())),
        nearest=float(top(s).diagonal(axis1=-2, axis2=-1).mean()),
        assignment=float(top(totals)[..., 0].mean()), mappings=mapping,
        rank=1+sum(x > mapping[0] for x in mapping[1:]),
        upper_count=sum(x >= mapping[0] for x in mapping),
        inclusive_tail=sum(x >= mapping[0] for x in mapping)/len(perms))
    if s.shape[1] == len(SETS):
        answer["by_frame"] = dict(zip(SETS, a.mean((0, 2)).tolist()))
        answer["by_writer"] = {w: float(a[:, [key[0] == w for key in SETS]].mean())
                               for w in "abc"}
    return answer


def summarize(arrays):
    result = {}
    for k, frames in VIEWS.items():
        s, d = (np.stack([bank[key] for bank in arrays]) for key in (k, k+"_direction"))
        size = 2 if k == "binary" else 3
        assert s.shape == (len(arrays), frames, size, size)
        assert d.shape == (*s.shape[:2], size*(size-1)//2)
        assert np.isfinite(s).all() and np.isfinite(d).all()
        result[k] = summary(s, d)
    return result


def decision(grid):
    pooled = grid["chemistry"]["primary"]
    def score(key):
        return grid[key]["primary"]["individual"]

    checks = {"terms": min(pooled["by_term"].values()) > 0.5,
              "counts": score("chemistry") > score("counts"),
              "random": score("chemistry") > score("random")}
    familiar, specific = {}, {}
    for draw in ("100a_", "100b_"):
        name = draw+"chemistry"
        x = grid[name]["primary"]
        familiar[name] = grid[name]["control"]["individual"] > 0.5
        checks[draw+"writers"] = min(x["by_writer"].values()) > 0.5
        checks[draw+"mapping"] = x["upper_count"] == 1
        for control in ("general", "scrambled"):
            specific[draw+control] = score(name) - score(draw+control)
    passed = all(familiar.values()) and all(checks.values())
    return dict(familiar=familiar, checks=checks, chemistry_gains=specific,
                outcome=("inconclusive" if not all(familiar.values()) else
                         "pass" if passed else "fail"),
                chemistry_specific=passed and min(specific.values()) > 0)


def exposure(pack):
    result = {}
    for key in ("chemistry_a", "chemistry_b", "general_a", "general_b"):
        result[key] = {}
        with np.load(pack/f"exposure_{key}.npz") as data:
            for label in TERMS:
                x = data[label]
                flags = x[:, 3:]
                result[key][label] = dict(total=len(x), articles=len(np.unique(x[:, 0])),
                    hyphen=int(x[:, 2].sum()), near=int(flags.any(1).sum()),
                    literal=dict(zip(CUES, flags.sum(0).tolist(), strict=True)))
    return result


def main(raw, pack, out):
    for folder in (raw, pack):
        verify(folder)
    lock = json.loads((raw/"lock.json").read_bytes())
    assert lock["pack"] == digest(pack/"manifest.json")
    assert lock["random"] == list(SEEDS) and lock["tolerance"] == TOL
    names = [f"random_{seed}" for seed in SEEDS]
    arrays = {}
    for key in (*BANKS, "counts", *names):
        with np.load(raw/(key+".npz")) as bank:
            arrays[key] = dict(bank)
    grid = {k: summarize([v]) for k, v in arrays.items()}
    for d in DOMAINS:
        grid[d] = summarize([arrays["100"+r+"_"+d] for r in "ab"])
    grid["random"] = summarize([arrays[k] for k in names])
    out.mkdir()
    save(out/"decision.json", dict(tier=TIER, raw=digest(raw/"manifest.json"),
         pre_run_bundle_sha256=digest(raw/"lock.json"), terms=TERMS,
         order=list(permutations(range(3))), binary_order=list(permutations(range(2))),
         **decision(grid)))
    save(out/"grid.json", grid)
    save(out/"exposure.json", exposure(pack))
    seal(out)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
