"""M3D-08. Follow individual queries on the immutable M3D-07 reference points."""

from dataclasses import dataclass, replace
import gzip
from hashlib import sha256
import json

import numpy as np
from scipy.special import i0e, i1e
from zero_nn.coherence_capital import _prepare_symmetric_coupling, _safe_frobenius_normalize

from . import native_atlas as native
from .adapter import RESULTS, digest, require
from .native_run import encode
from .native_summary import IMAGES
from .readout import continuous_weights
from .transition_atlas import train_targets

MAPS = {"d16_one": 1., "d16_half": .5}
RULES = {"half": .5, "one": 1.}
TRAIN, TEST = ["R1", "R2", "R4", "R5"], ["R3", "R6"]
SEED = 20261217
BASE = RESULTS / "dimension01"


@dataclass(frozen=True)
class Field:
    """Only the uncentered fields read by the original insertion solver."""
    Z_anchors: np.ndarray
    C_cov: np.ndarray
    gamma_self: float
    I_phi: float
    center_K: bool = False


def restore(kernel, anchors, p):
    # Repeat the non-dimensional arithmetic in solve_coherence_capital_lohe.
    z = np.array(anchors, dtype=float)
    u, scale = _safe_frobenius_normalize(_prepare_symmetric_coupling(kernel)[0])
    align = float(np.sum(z * (u @ z)))
    cov = z.T @ z
    gamma = (2. * p * float(len(z)) * align) / float(np.sum(cov * cov))
    z.flags.writeable = cov.flags.writeable = False
    return Field(z, cov, float(scale * gamma), float(scale * align))


def indices(ids):
    return [[rid, i, d] for rid in ids for i in range(1, IMAGES[rid]-1) for d in (1, -1)]


def blocks(ref, queries, scale):
    """Current descriptor discrepancies, channel assignment local to each block."""
    out = {}
    for key, slots in (("geometry", [0, 4]), ("electronic", [1, 2, 3])):
        a, b = (x[..., slots] / scale[slots] for x in (ref, queries))
        out[key] = np.minimum(*(np.mean((b[:, None] - order[None])**2, axis=(2, 3))
                                for order in (a, a[:, ::-1]))).tolist()
    return out


def read(sim, labels):
    w, beta, capped = continuous_weights(sim)
    return dict(weights=w.tolist(), beta=beta.tolist(), capped=capped.tolist(),
                pred=(w @ labels).tolist())


def placement(edges, field, labels):
    """Every prefix starts from the same links. No solver instrumentation."""
    z = field.Z_anchors
    trace = np.stack([native.insert(edges, field, query_steps=k) for k in range(41)])
    cost = (-np.sum(trace * (edges @ z), axis=2)
            + (field.gamma_self / (2 * len(z))) * np.sum(trace * (trace @ field.C_cov), axis=2))
    require(np.isfinite(cost).all() and np.max(np.diff(cost, axis=0)) <= 1e-12,
            "Local descent failed")
    sim = trace[-1] @ z.T
    return dict(edges=edges.tolist(), trace=trace.tolist(), cost=cost.tolist(),
                **read(sim, labels)), sim


def matched(edges, initial, perm):
    def match(e):
        return e * (edges.mean(1, keepdims=True) / e.mean(1, keepdims=True))

    gain = edges / initial
    moved = gain[:, perm]
    restored = moved[:, np.argsort(perm)]
    require(np.array_equal(restored, gain) and np.allclose(initial * restored, edges,
                                                         rtol=1e-14, atol=0), "Gain drift")
    return match(initial), match(initial * moved)


def trajectory(initial, field, alternate, labels, perm):
    stages, edges = [], initial.copy()
    for t in range(9):
        stage, sim = placement(edges, field, labels)
        stages.append(stage)
        if t < 8:
            edges += (sim * i1e(edges) / i0e(edges) - 2 * edges / 25) / 8
    motion = np.linalg.norm(edges - initial, axis=1) / np.linalg.norm(initial, axis=1)
    require(np.isfinite(motion).all() and motion.min() > 0 and edges.min() > 0, "Stalled links")
    scaled, shuffled = matched(edges, initial, perm)
    controls = {}
    for key, e, bath in (("opposite", edges, alternate), ("scaled", scaled, field),
                         ("shuffled", shuffled, field), ("restored", edges, field)):
        state = native.insert(e, bath)
        vote = read(state @ bath.Z_anchors.T, labels)
        if key == "restored":
            require(np.array_equal(state, stages[-1]["trace"][-1])
                    and all(vote[k] == stages[-1][k] for k in vote), "Readout drift")
        else:
            controls[key] = dict(edges=e.tolist(), state=state.tolist(), **vote)
    return dict(stages=stages, motion=motion.tolist(), gamma=field.gamma_self, controls=controls)


def archived(name):
    row = json.loads(gzip.decompress((BASE / f"{name}.json.gz").read_bytes()))
    require(row["pre_run_bundle_sha256"] == digest(BASE / "lock.json")
            and row["name"] == name and row["dim"] == 16 and row["p"] == MAPS[name],
            "Wrong reference archive")
    fold, other = [row[key][2] for key in ("folds", "crossed")]
    require(fold["family"] == other["family"] == "substitution" and fold["seed"] == SEED
            and fold["train"] == TRAIN and fold["test"] == TEST and other["q"] == 1.5 - MAPS[name],
            "Unexpected split")
    return fold, other


def verify_endpoints(fold, other, arms, direct, p):
    def predictions(rows):
        return np.concatenate([rows[rid] for rid in TEST]).reshape(-1, 2).tolist()

    diag, old = fold["diagnostics"]["live"], fold["predictions"]
    require(direct["pred"] == predictions(old["live/direct"]), "Direct forecast drift")
    for key, q in RULES.items():
        arm = arms[key]
        first, last = arm["stages"][0], arm["stages"][-1]
        if p == q:
            require(first["pred"] == predictions(old["live/fixed"]), "Fixed forecast drift")
            ref, weights, votes, pred = diag, fold["weights"], fold["votes"]["live/atlas"], old["live/atlas"]
        else:
            ref, weights, votes, pred = other, other["weights"], other, other["predictions"]
        require(last["trace"][-1] == ref["queries"] and arm["motion"] == ref["motion"]
                and last["weights"] == weights and last["pred"] == predictions(pred)
                and all(last[k] == votes[k] for k in ("beta", "capped")), "Archived arrival drift")


def measure(parent, name, bundle, reverse=False):
    p = MAPS[name]
    fold, other = archived(name)
    paths = {row["id"]: row for row in parent["paths"]}
    require(list(paths) == list(IMAGES)
            and [k for k, v in paths.items() if v["family"] == "substitution"] == TEST
            and [k for k in paths if k not in TEST] == TRAIN, "Split drift")

    def stack(ids):
        return np.concatenate([parent["states"][rid]["live"] for rid in ids]).reshape(-1, 2, 12)

    ids = {rid: sha256(encode(parent["states"][rid]["live"])).hexdigest() for rid in paths}
    require(len(set(ids.values())) == len(ids), "Duplicate feature path")
    ref, queries = stack(TRAIN), stack(TEST)
    require(len(ref) == len(indices(TRAIN)) == 164 and len(queries) == len(indices(TEST)) == 76,
            "Missing approaches")
    labels = np.concatenate([train_targets(paths[k]) for k in TRAIN])
    kernel, initial, raw, scale = native.affinity(ref, queries)
    initial.flags.writeable = False
    diag = fold["diagnostics"]["live"]
    require(np.array_equal(scale, diag["scale"]), "Scale drift")
    field = restore(kernel, diag["anchors"], p)
    require(field.Z_anchors.shape == (164, 16), "Incorrect reference geometry")
    fields = {key: replace(field, gamma_self=field.gamma_self * (q/p)) for key, q in RULES.items()}
    perm = np.random.default_rng(SEED).permutation(len(ref))
    arms = {}
    for key in (reversed(RULES) if reverse else RULES):
        alternate = fields["one" if key == "half" else "half"]
        arms[key] = trajectory(initial, fields[key], alternate, labels, perm)
    require(np.array_equal(field.Z_anchors, diag["anchors"])
            and arms["one"]["stages"][0]["trace"][0] == arms["half"]["stages"][0]["trace"][0],
            "Initial state or reference drift")
    direct = read(raw, labels)
    verify_endpoints(fold, other, arms, direct, p)
    targets = np.concatenate([train_targets(paths[k]) for k in TEST])
    return dict(name=name, p=p, pre_run_bundle_sha256=bundle, paths=ids, references=indices(TRAIN),
                queries=indices(TEST), anchors=diag["anchors"], alignment=field.I_phi,
                reference_steps=diag["steps"], converged=diag["converged"], permutation=perm.tolist(),
                labels=labels.tolist(), targets=targets.tolist(), direct=direct, arms=arms,
                distances=blocks(ref, queries, scale))
