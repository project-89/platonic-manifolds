"""Score requests before decoding. Refusing to ask and abstaining after a reply differ."""
import numpy as np

from ..living.study import require
from .observer import FAMILIES
from .pulse import TIMES

POLICIES = ("live_match", "frozen_match", "live_contrast", "frozen_contrast",
            "uniform", "popular", "exact", "passive")


def numerical(traces):
    residual = 0.
    for bundle in traces.values():
        for mode, trace in bundle.items():
            k = trace["bonds"]
            require(np.array_equal(trace["times"], TIMES) and np.all(k > 0)
                    and (np.diff(trace["capital"], axis=0) >= -1e-9).all(), "pulse state")
            require((k == 1.).all() if mode == "frozen" else
                    (np.abs(k[-1]-1.) > 1e-6).all(), "motion")
        for field in ("profiles", "worlds", "bonds"):
            error = np.max(np.abs(bundle["live"][field]-bundle["fine"][field]))
            residual = max(residual, float(error))
    require(residual < 1e-6, "step refinement")
    return residual


def evaluate(plan, choice, oracle):
    require(choice["ambiguous"].all(), "target already known")
    require(np.array_equal(choice["exact"], oracle["separators"]), "separation")
    report = {}
    for f, family in enumerate(FAMILIES):
        active = plan["active"][:, f]
        yes = oracle["goals"][:, f]
        use = choice["uniform"][:, f]
        helpful = oracle["separators"][:, f]
        possible = helpful.any(axis=1)
        answers = oracle["replies"][:, f].transpose(0, 2, 1)
        prediction = np.take_along_axis(choice["predictions"][:, f], answers.clip(min=0), axis=2)
        comparisons = active[:, None, :]
        hit = comparisons & (prediction == yes[:, None, :])
        wrong = comparisons & (prediction >= 0) & ~hit
        data = dict(histories=len(possible), feasible=int(possible.sum()),
                    impossible=int((~possible).sum()), trials=int(active.sum()),
                    feasible_trials=int(active[possible].sum()),
                    by_clues=[], margins={}, scores={})
        for count in range(3):
            rows = use.sum(axis=1) == 5-count
            data["by_clues"].append(dict(histories=int(rows.sum()), feasible=int(possible[rows].sum()),
                                         survivors=sorted(set(map(int, active[rows].sum(axis=1))))))
        for mode in ("live", "frozen"):
            distance = choice[mode+"_distance"][:, f]
            data["margins"][mode] = dict(
                largest_match=float(distance[helpful].max()) if helpful.any() else None,
                smallest_nonmatch=float(distance[use & ~helpful].min()))
        for policy in POLICIES:
            ask = choice[policy][:, f] if policy != "passive" else np.zeros_like(use)
            require(not (ask & ~use).any(), "off-menu offer")
            weights = ask/np.maximum(ask.sum(axis=1, keepdims=True), 1)
            answered = ask.any(axis=1)
            waste = (ask & ~helpful).any(axis=1)
            miss = possible & ~(ask & helpful).any(axis=1)
            correct = float((hit * weights[..., None]).sum())
            errors = float((wrong * weights[..., None]).sum())
            data["scores"][policy] = dict(
                asked=int(answered.sum()), wasted=int(waste.sum()),
                unnecessary=int((answered & ~possible).sum()), missed=int(miss.sum()),
                differing=int((ask != helpful).any(axis=1).sum()),
                replies=int(active[answered].sum()), correct=correct, wrong=errors,
                abstained=float(active.sum()-correct-errors))
        report[family] = data
    return report


def combine(rows, expected):
    ok = len(rows) == expected and all(row["ready"] for row in rows)
    report = dict(complete=ok, families={})
    for family in FAMILIES:
        records = [r["results"][family] for r in rows if r["ready"]]
        if not records:
            continue
        scores = {}
        for name in POLICIES:
            scores[name] = {k: round(sum(r["scores"][name][k] for r in records), 8)
                            for k in records[0]["scores"][name]}
        checks = {}
        for name in ("live_match", "frozen_match", "live_contrast", "frozen_contrast"):
            def passed(r):
                s = r["scores"][name]
                if s["wasted"] or s["missed"] or s["wrong"] or s["correct"] != r["feasible_trials"]:
                    return False
                if family == "free":
                    return r["feasible"] == 0 and s["asked"] == 0
                return (r["feasible"] > 0 and r["impossible"] > 0 and
                        s["correct"] > r["scores"]["uniform"]["correct"])
            checks[name] = ok and all(passed(r) for r in records)
        def beats(r):
            live, frozen = [r["scores"][k+"_match"] for k in ("live", "frozen")]
            return (live["correct"] > frozen["correct"] and live["wrong"] <= frozen["wrong"]
                    and live["wasted"] <= frozen["wasted"])
        totals = {k: sum(r[k] for r in records) for k in
                  ("histories", "feasible", "impossible", "trials", "feasible_trials")}
        report["families"][family] = dict(**totals, scores=scores, passed=checks,
                                          adaptive_gain=ok and all(beats(r) for r in records))
    return report
