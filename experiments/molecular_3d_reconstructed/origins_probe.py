"""M3D-09. Perturb incident links only, on the two sealed substitution maps."""

from dataclasses import replace
import gzip
from hashlib import sha256
import json

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import i0e, i1e

from . import native_atlas as native
from .adapter import RESULTS, digest, require
from .insertion_trace import MAPS, RULES, SEED, TEST, TRAIN, archived, indices, matched, restore
from .native_run import encode
from .origins_work import mechanics
from .readout import continuous_weights
from .transition_atlas import train_targets

BASE = RESULTS / "insertion01"
SEEDS = tuple(range(SEED + 1, SEED + 33))
BLOCKS = dict(geometry=(0, 4), electronics=(1, 2, 3), approach=(5, 6, 7),
              spacing=(8,), previous=(9, 10), carried=(11,))
SLOTS = ("distance", "alignment", "bond_index", "equilibrium", "rms_distance",
         "distance_rate", "mean_rate", "rms_rate", "interval", "prev_alignment",
         "prev_equilibrium", "living")
ALL = tuple(range(12))
FULL = 2**len(BLOCKS) - 1


def order(items, reverse):
    return reversed(items) if reverse else iter(items)


def descriptors(ref, query, scale):
    """Reference degrees never see masks. Mask comparisons retain the denominator."""
    a, b = ref / scale, query / scale

    def distance(x, y):
        def flat(v):
            return v.reshape(len(v), -1)
        return np.minimum(cdist(flat(x), flat(y), "sqeuclidean"),
                          cdist(flat(x), flat(y[:, ::-1]), "sqeuclidean")) / 24

    ref_affinity = 1 / (1 + distance(a, a))
    np.fill_diagonal(ref_affinity, 0.)
    inv = 1 / np.sqrt(((ref_affinity + ref_affinity.T)/2).sum(1))

    def subset(slots, match=None):
        keep = np.zeros(12)
        keep[list(slots)] = 1
        raw = 1 / (1 + distance(b * keep, a * keep))
        e = raw * inv[None, :] / np.sqrt(raw.sum(1, keepdims=True))
        if match is not None:
            e *= match.sum(1, keepdims=True) / e.sum(1, keepdims=True)
            require(np.max(abs(e.mean(1)-match.mean(1))) < 1e-12, "Row strength drift")
        return raw, e
    return subset


def vote(sim, labels):
    w, _, cap = continuous_weights(sim)
    return dict(pred=(w @ labels).tolist(), caps=int(cap.sum()))


def adapt(initial, field, labels, save=False, pull_only=False):
    """Same eight updates, with the analytic pure-attraction limit at q=0."""
    steps = 0 if pull_only else 40
    z = field.Z_anchors
    e = initial.copy()
    for t in range(9):
        state = native.insert(e, field, query_steps=steps)
        sim = state @ z.T
        if t == 0:
            fixed = vote(sim, labels)
        if t < 8:
            e += (sim * i1e(e) / i0e(e) - 2*e / 25) / 8
    require(e.min() > 0 and np.linalg.norm(e-initial, axis=1).min() > 0, "Stalled or invalid links")
    live = vote(sim, labels)
    if save:
        live["state"] = state.tolist()
    return dict(fixed=fixed, live=live)


def intervention_grid(subset, initial, fields, labels, reverse):
    z = fields["half"].Z_anchors
    masks, omissions = {}, {}
    for mask in order(range(FULL + 1), reverse):
        slots = [s for i, block in enumerate(BLOCKS.values()) if mask & (1 << i) for s in block]
        raw, edges = subset(slots)
        row = dict(pull=(edges @ z).tolist(), direct=vote(raw, labels))
        for key in order(RULES, reverse):
            row[key] = adapt(edges, fields[key], labels, save=mask == FULL)
        masks[str(mask)] = row
    groups = {**BLOCKS, **{key: (i,) for i, key in enumerate(SLOTS)}}
    require(len(groups) == 18, "Overlapping group names")
    for name in order(groups, reverse):
        _, edges = subset([i for i in ALL if i not in groups[name]], initial)
        row = dict(pull=(edges @ z).tolist())
        for key in order(RULES, reverse):
            row[key] = adapt(edges, fields[key], labels, save=True)
        omissions[name] = row
    return masks, omissions


def trace_arm(arm, initial, field, labels, reverse):
    stages = arm["stages"]
    z = field.Z_anchors
    require(field.gamma_self == arm["gamma"] and np.array_equal(initial, stages[0]["edges"]),
            "Insertion scale drift")
    work = mechanics(stages, z, field.gamma_self)
    before, after = [], []
    for s in stages:
        start, end = np.array(s["trace"][0]), np.array(s["trace"][-1])
        before.append(vote(start @ z.T, labels))
        after.append(vote(end @ z.T, labels))
        require(after[-1]["pred"] == s["pred"], "Stored forecast mismatch")

    def last(e):
        x = native.insert(e, field)
        return vote(x @ z.T, labels)

    final = np.array(stages[-1]["edges"])
    shuffles = {}
    for seed in order((SEED, *SEEDS), reverse):
        perm = np.random.default_rng(seed).permutation(len(z))
        scaled, shuffled = matched(final, initial, perm)
        require(np.max(abs(shuffled.mean(1) - final.mean(1))) < 1e-12, "Strength mismatch")
        shuffles[str(seed)] = last(shuffled)
        if seed == SEED:
            scale_control = last(scaled)
            require(scale_control["pred"] == arm["controls"]["scaled"]["pred"]
                    and shuffles[str(seed)]["pred"] == arm["controls"]["shuffled"]["pred"],
                    "Original controls changed")
    require(last(final) == after[-1], "Readout restoration failed")
    return dict(work=work, before=before, after=after, shuffles=shuffles, scaled=scale_control)


def measure(parent, name, bundle, reverse=False):
    old = json.loads(gzip.decompress((BASE / f"{name}.json.gz").read_bytes()))
    fold, _ = archived(name)
    diag = fold["diagnostics"]["live"]
    require(old["pre_run_bundle_sha256"] == digest(BASE / "lock.json") and old["name"] == name
            and old["p"] == MAPS[name] and old["anchors"] == diag["anchors"]
            and old["queries"] == indices(TEST) and old["references"] == indices(TRAIN),
            "Reference or row identity drift")
    paths = {row["id"]: row for row in parent["paths"]}
    hashes = {r: sha256(encode(parent["states"][r]["live"])).hexdigest() for r in paths}
    require(hashes == old["paths"] and len(set(hashes.values())) == len(TRAIN + TEST)
            and [r for r in paths if paths[r]["family"] == "substitution"] == TEST
            and [r for r in paths if r not in TEST] == TRAIN, "Split or path drift")

    def stack(ids):
        return np.concatenate([parent["states"][r]["live"] for r in ids]).reshape(-1, 2, 12)

    labels = np.concatenate([train_targets(paths[k]) for k in TRAIN])
    require(np.array_equal(labels, old["labels"]), "Reference label drift")
    ref, query = stack(TRAIN), stack(TEST)
    kernel, initial, raw, scale = native.affinity(ref, query)
    initial.flags.writeable = False
    subset = descriptors(ref, query, scale)
    ref_raw, ref_edges = subset(ALL)
    require(np.array_equal(ref_edges, initial) and np.array_equal(raw, ref_raw)
            and np.array_equal(scale, diag["scale"]), "Full feature reconstruction failed")
    base = restore(kernel, old["anchors"], old["p"])
    fields = {key: replace(base, gamma_self=base.gamma_self * (q/old["p"])) for key, q in RULES.items()}
    direct = vote(raw, labels)
    require(old["direct"]["pred"] == direct["pred"], "Direct forecast drift")
    arms = {k: trace_arm(old["arms"][k], initial, fields[k], labels, reverse)
            for k in order(RULES, reverse)}
    pure = adapt(initial, replace(base, gamma_self=0.), labels, pull_only=True)
    require(all(pure["fixed"] == arm["before"][0] for arm in arms.values()), "Initial pull drift")

    out = dict(name=name, p=old['p'], pre_run_bundle_sha256=bundle, queries=indices(TEST), direct=direct,
               arms=arms, pure=pure, labels=labels.tolist(), anchors=old["anchors"])
    if name == "d16_one":
        masks, omissions = intervention_grid(subset, initial, fields, labels, reverse)
        full = masks[str(FULL)]
        require(full["direct"] == direct and all(full[k]["fixed"] == arms[k]["after"][0]
                and full[k]["live"]["pred"] == arms[k]["after"][-1]["pred"]
                and full[k]["live"]["state"] == old["arms"][k]["stages"][-1]["trace"][-1]
                for k in RULES), "Mask restoration failed")
        out.update(masks=masks, omissions=omissions)
    require(np.array_equal(base.Z_anchors, old["anchors"]), "Reference drift")
    targets = np.concatenate([train_targets(paths[k]) for k in TEST])
    require(np.array_equal(targets, old["targets"]), "Target drift")
    out["targets"] = targets.tolist()
    return out
