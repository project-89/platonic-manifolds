"""M3D-10. Refit each reference atlas and cross the primary query cadences."""

import numpy as np

from . import native_atlas as native
from .adapter import require
from .dimension_atlas import BUDGET, insert_queries, start
from .grid_states import COUNTS, GRIDS, dataset
from .insertion_trace import SEED, TRAIN
from .readout import continuous_weights, hard_weights

NREF = 2 * sum(COUNTS[k] for k in TRAIN)
WIDTH, P, Q = 16, 1., .5
EXTRA = ("h60", "h120", "window60")
CELLS = ("native", "native_blind", *(g[0] for g in GRIDS),
         "frozen60", "absent60", "frozen120", "absent120")
CROSS = {"h60": "h120", "h120": "h60"}
CADENCE = {name: interval for name, interval, _, _ in GRIDS}
CADENCE.update(frozen60=.6, absent60=.6, frozen120=1.2, absent120=1.2)


def read(bath, incident, direct, labels):
    fixed, query, motion = insert_queries(incident, bath, Q)
    out = dict(position=query.tolist(), motion=motion)
    for key, sim in (("direct", direct), ("fixed", fixed @ bath.Z_anchors.T),
                     ("live", query @ bath.Z_anchors.T)):
        weights, beta, capped = continuous_weights(sim)
        out[key] = dict(weights=weights.tolist(), pred=(weights @ labels).tolist(),
                        beta=beta.tolist(), caps=int(capped.sum()), top=hard_weights(sim).tolist())
    return out


def solve(x, labels, seed, interval=None, alternate=None, *, budget=BUDGET):
    n = len(labels)
    kernel, edges, direct, scale = native.affinity(x[:n], x[n:])
    if interval is not None:
        require(np.all(x[..., 8] == 0), "Explicit interval in blind arm")
        explicit = x.copy()
        explicit[..., 8] = interval
        checked = native.affinity(explicit[:n], explicit[n:])
        require(all(np.array_equal(u, v) for u, v in zip(checked, (kernel, edges, direct, scale))),
                "Constant interval changed affinities")
    _, bath = native.settle(kernel, dim=WIDTH, p=P, steps=budget, seed=seed, tol=1e-6,
                            Z_init=start(n, WIDTH, seed))
    require(bath.monotone_legal and bath.n_accepted_steps <= budget, "Invalid solve")
    anchors = bath.Z_anchors.copy()
    out = dict(seed=seed, scale=scale.tolist(), anchors=anchors.tolist(), pr=float(bath.pr),
               steps=int(bath.n_accepted_steps), stop=bath.stop_reason, converged=bool(bath.converged),
               gradient=float(bath.final_rel_grad), capital=list(bath.capital_history),
               own=read(bath, edges, direct, labels))
    if alternate is not None:
        check, alt_edges, alt_direct, alt_scale = native.affinity(x[:n], alternate)
        require(np.array_equal(kernel, check) and np.array_equal(scale, alt_scale),
                "Crossed queries moved training statistics")
        out["cross"] = read(bath, alt_edges, alt_direct, labels)
    require(np.array_equal(anchors, bath.Z_anchors), "Anchor drift")
    return out


def measure(parent, bundle, reverse=False):
    info, arms = dataset(parent)
    require(set(arms) == set(CELLS), "Condition set drift")
    labels = np.asarray(info["targets"][:NREF])
    require(labels.shape == (84, 2) and len(info["ids"]) == 140, "Coverage drift")
    fits = {}
    jobs = [(k, SEED) for k in CELLS] + [(k, SEED+1) for k in EXTRA]
    for key, seed in (reversed(jobs) if reverse else jobs):
        x = arms[key]
        x.flags.writeable = False
        alternate = arms[CROSS[key]][NREF:] if seed == SEED and key in CROSS else None
        name = key if seed == SEED else "second_" + key
        fits[name] = solve(x, labels, seed, CADENCE.get(key), alternate)
    return dict(pre_run_bundle_sha256=bundle, **info, states={k: v.tolist() for k, v in arms.items()},
                fits=fits)
