"""M2D-I5 offline analysis of matched per-triple accuracies."""
import numpy as np
from scipy.stats import t

SEED, DRAWS, ALPHA = 891685, 10_000, .05
CONTRASTS = (
    *(("7", "state", "live", c) for c in ("live_wrong", "live_shuffle", "fixed", "fp")),
    *(("7", "residual", "live", c) for c in ("live_wrong", "live_shuffle")),
    *(("14", "raw_name", "zeronn", c) for c in
      ("zeronn_wrong", "zeronn_shuffle", "fixed", "fp", "live", "gaussian")),
)


def interval(values, boot):
    low, high = np.quantile(values[boot].mean(axis=1), [.025, .975])
    return dict(mean=float(values.mean()), low=float(low), high=float(high))


def clustered(delta, groups):
    """Equal weight per triple, with centered differences summed within stem."""
    sums = np.bincount(groups, weights=delta - delta.mean())
    g = len(sums)
    se = np.sqrt(g / (g - 1) * (sums ** 2).sum()) / len(delta)
    # Tied-credit averages lie on a 1/144 grid. Ignore cancellation noise
    # when every cluster has exactly the same mean, including nonzero means.
    if se < 32 * np.finfo(float).eps:
        se = 0.
    p = float(t.sf(delta.mean() / se, g - 1)) if se else 1.
    return dict(se=float(se), df=g - 1, p=p)


def decisions(rows):
    """Adjust once across all stem tests and require each specified control."""
    adjusted = 0.
    # Retain all 12 slots even if only the first recipient could run. This
    # gives the upper bound attained by assigning absent tests p = 1.
    for rank, row in enumerate(sorted(rows, key=lambda r: r["p"])):
        adjusted = min(1., max(adjusted, (len(CONTRASTS) - rank) * row["p"]))
        row.update(p_holm=adjusted, reject=adjusted <= ALPHA)
    passed = {(r["endpoint"], r["control"]) for r in rows if r["reject"]}

    def both(endpoint, a, b):
        return (endpoint, a) in passed and (endpoint, b) in passed

    state = both("state", "live_wrong", "live_shuffle")
    name = both("raw_name", "zeronn_wrong", "zeronn_shuffle")
    return dict(state_7=state,
                residual_7=state and both("residual", "live_wrong", "live_shuffle"),
                living_state_7=state and both("state", "fixed", "fp"),
                raw_name_14=name,
                combined_beats_direct_baselines_14=name and both("raw_name", "fixed", "fp"),
                zeronn_name_14=name and both("raw_name", "live", "gaussian"))


def summarize(panel, models):
    """Share whole-triple resamples across all arms and contrasts in each stratum."""
    strata = {}
    triples = panel["triples"]
    for kind in ("stem", "atc"):
        idx = [i for i, r in enumerate(triples) if r["kind"] == kind]
        labels, groups = np.unique([triples[i]["label"] for i in idx], return_inverse=True)
        n = len(idx)
        boot = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
        means, values = {}, {}
        for size, endpoints in models.items():
            means[size] = {}
            for endpoint, arms in endpoints.items():
                subset = {arm: np.asarray(x, dtype=float)[idx] for arm, x in arms.items()}
                values[size, endpoint] = subset
                means[size][endpoint] = {
                    arm: interval(x, boot) for arm, x in subset.items()
                }
        contrasts = []
        for size, endpoint, arm, control in CONTRASTS:
            if size not in models:
                continue
            arms = values[size, endpoint]
            delta = arms[arm] - arms[control]
            row = dict(size=size, endpoint=endpoint, arm=arm, control=control,
                       **interval(delta, boot))
            if kind == "stem":
                row.update(clustered(delta, groups))
            contrasts.append(row)
        strata[kind] = dict(n=n, groups=len(labels), models=means, contrasts=contrasts)
    gates = decisions(strata["stem"]["contrasts"])
    if set(models)=={"7"}:
        gates = {k:v for k,v in gates.items() if k.endswith("_7")}
    return dict(tier="PRELIMINARY / EXPLORATORY", seed=SEED, draws=DRAWS, alpha=ALPHA,
                scope="Descriptive 95% triple percentile intervals. One-sided stem-clustered "
                      "t tests with Holm correction on the 12 stem contrasts only.",
                strata=strata, decisions=gates)
