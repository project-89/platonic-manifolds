"""M3D-08. Rebuild placement losses and signed donor contributions from raw traces."""

import numpy as np

from .adapter import require
from .insertion_trace import RULES, TEST, TRAIN, indices
from .readout import continuous_weights
from .transition_summary import MARGIN, TARGETS


def floors(y):
    pair = y.reshape(len(TEST), -1, 2, 2)
    floor = np.mean(((pair[:, :, 0] - pair[:, :, 1])/2)**2, axis=1)
    require(np.isfinite(floor).all() and floor.min() > 0, "Degenerate pair floor")
    return floor


def loss(pred, y, floor):
    err = (pred - y).reshape(len(TEST), -1, 2, 2)
    total = np.mean(err**2, axis=(1, 2)) / floor
    shared = np.mean(err.mean(2)**2, axis=1) / floor
    contrast = np.mean(((err[:, :, 0] - err[:, :, 1])/2)**2, axis=1) / floor
    require(np.allclose(total, shared + contrast, atol=1e-12, rtol=1e-12), "Pair split drift")
    return np.stack((total, shared, contrast))


def describe(scores):
    return {target: {key: dict(paths=dict(zip(TEST, values[:, j].tolist())),
                               family=float(values[:, j].mean()))
                     for key, values in zip(("loss", "mean", "contrast"), scores)}
            for j, target in enumerate(TARGETS)}


def decision(early, final, caps):
    return ("PASS" if final.mean() > MARGIN and early.mean() - final.mean()/2 > MARGIN
            and min(early.min(), final.min()) > MARGIN and not caps else "HONEST NULL")


def split(low, high, high_on_low, low_on_high):
    current = ((high_on_low - low) + (high - low_on_high))/2
    history = ((low_on_high - low) + (high - high_on_low))/2
    require(np.allclose(current + history, high-low, atol=1e-12, rtol=1e-12), "Crossed split drift")
    return dict(placement=describe(current), history=describe(history),
                interaction=describe((high-low_on_high) - (high_on_low-low)))


def credit(left, right, labels, y, floor):
    """By query and donor, relative to a fixed zero-change origin."""
    a, b = right @ labels, left @ labels
    change = (right-left)[:, :, None] * labels[None] * (a+b-2*y)[:, None, :]
    require(np.allclose(change.sum(1), (a-y)**2 - (b-y)**2, rtol=1e-11, atol=1e-14),
            "Signed attribution mismatch")
    return change / floor


def check_vote(row, labels):
    w = np.asarray(row["weights"])
    require(w.shape == (76, 164) and w.min() >= 0 and np.max(abs(w.sum(1)-1)) < 1e-12
            and np.array_equal(w @ labels, row["pred"]), "Vote mismatch")
    return w


def proximity(w, distances, donors):
    return dict(mass={rid: float(w[:, mask].sum(1).mean()) for rid, mask in donors.items()},
                **{k: float((w * v).sum(1).mean()) for k, v in distances.items()})


def neighborhood(row, left, right, labels, y, floor, examples):
    donors = {rid: np.array([r == rid for r, _, _ in row["references"]]) for rid in TRAIN}
    result = {}
    for j, rid in enumerate(TEST):
        ids = np.array([i for i, (r, _, _) in enumerate(row["queries"]) if r == rid])
        a, b = left[ids], right[ids]
        dist = {k: np.asarray(v)[ids] for k, v in row["distances"].items()}
        moved = abs(a-b).sum(1)/2
        delta = credit(a, b, labels, y[ids], floor[j])
        detail = dict(half=proximity(a, dist, donors), one=proximity(b, dist, donors),
                      mean_tv=float(moved.mean()), top_switches=int((a.argmax(1) != b.argmax(1)).sum()),
                      contributions={target: {r: float(delta[:, m, k].sum(1).mean())
                                               for r, m in donors.items()}
                                     for k, target in enumerate(TARGETS)})
        if examples:
            i = int(np.argmax(delta[:, :, 0].sum(1)))
            def neighbors(w):
                return [dict(reference=row["references"][u], weight=float(w[i, u]),
                             label=float(labels[u, 0])) for u in np.argsort(-w[i], kind="stable")[:3]]
            detail["largest_force_increase"] = dict(query=row["queries"][ids[i]],
                target=float(y[ids[i], 0]), half=float((a @ labels)[i, 0]), one=float((b @ labels)[i, 0]),
                gap=float(delta[i, :, 0].sum()), half_top=neighbors(a), one_top=neighbors(b))
        result[rid] = detail
    return result


def summarize(row):
    require(row["queries"] == indices(TEST) and row["references"] == indices(TRAIN), "Row order")
    y, labels, z = (np.asarray(row[key]) for key in ("targets", "labels", "anchors"))
    require(y.shape == (76, 2) and labels.shape == (164, 2) and z.shape == (164, 16), "Shape drift")
    floor = floors(y)
    direct = check_vote(row["direct"], labels)
    stages, caps, control_caps = [], 0, sum(row["direct"]["capped"])
    arms = row["arms"]
    require(all(len(arms[key]["stages"]) == 9 for key in RULES), "Incomplete trace")
    scores, weights = {}, {}
    for t in range(9):
        entry = {}
        for key in RULES:
            r = arms[key]["stages"][t]
            trace, cost = np.array(r["trace"]), np.array(r["cost"])
            require(trace.shape == (41, 76, 16) and cost.shape == (41, 76)
                    and np.max(np.diff(cost, axis=0)) <= 1e-12, "Invalid placement")
            inner, ncap = [], 0
            for state in trace:
                w, _, capped = continuous_weights(state @ z.T)
                ncap += int(capped.sum())
                inner.append(loss(w @ labels, y, floor))
            require(np.array_equal(w, check_vote(r, labels)), "Terminal weight drift")
            caps += ncap
            scores[key] = np.asarray(inner)
            weights[key] = w
            entry[key] = dict(endpoint=describe(inner[-1]), capped=ncap,
                              mean_cost=cost.mean(1).tolist(),
                              inner={target: {rid: scores[key][:, 0, i, j].tolist()
                                              for i, rid in enumerate(TEST)}
                                     for j, target in enumerate(TARGETS)})
        gap = scores["one"] - scores["half"]
        entry.update(gap=describe(gap[-1]),
                     inner_gap={k: gap[:, 0, :, j].mean(1).tolist() for j, k in enumerate(TARGETS)},
                     neighborhoods=neighborhood(row, weights["half"], weights["one"],
                                                labels, y, floor, t == 8))
        for i, rid in enumerate(TEST):
            for j, k in enumerate(TARGETS):
                total = sum(entry["neighborhoods"][rid]["contributions"][k].values())
                require(abs(total-gap[-1, 0, i, j]) < 1e-10, "Path accounting mismatch")
        if t == 0:
            early = gap[-1].copy()
        stages.append(entry)

    controls, crossed = {}, {}
    for key, arm in arms.items():
        controls[key] = {}
        for name, c in arm["controls"].items():
            w = check_vote(c, labels)
            outcome = loss(w @ labels, y, floor)
            control_caps += sum(c["capped"])
            controls[key][name] = describe(outcome)
            if name == "opposite":
                crossed[key] = outcome

    final = gap[-1]
    first = stages[0]["inner_gap"]["force"]
    threshold = final[0, :, 0].mean()/2
    persistent = next((k for k in range(41) if min(first[k:]) > threshold), None)
    return dict(name=row["name"], reference_steps=row["reference_steps"], converged=row["converged"],
                floors=floor.tolist(), stages=stages, controls=controls,
                zero=describe(loss(np.zeros_like(y), y, floor)),
                direct=describe(loss(direct @ labels, y, floor)),
                split=split(scores["half"][-1], scores["one"][-1], crossed["half"], crossed["one"]),
                adaptation=describe(final - early), first_persistent_budget=persistent,
                trajectory_caps=caps, control_caps=control_caps,
                primary=decision(early[0, :, 0], final[0, :, 0], caps) if row["p"] == 1 else None)
