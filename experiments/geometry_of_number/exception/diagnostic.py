"""Post-run mechanism checks. No refitting, new searches or decision thresholds."""
import argparse
import numpy as np

from ..living.run import encode, read
from ..living.study import require
from .figure import ROOT


def diagnose():
    folder = ROOT/"run"
    plans = read(folder, "walk_plans")
    posterior = read(folder, "walk_options")["posterior"]
    live = read(folder, "walk_live")
    k, x = live["write"][:, -1], live["probe"]
    def comparisons(y):
        return np.sign(y[:, :, None]-y[:, None, :])
    require(np.array_equal(comparisons(k), comparisons(x)), "probe changed order")
    best = plans["local"]
    mass = np.take_along_axis(posterior, best, axis=1)
    optimal = mass @ np.arange(1, 16)
    out = {}
    for name in ("live", "mass", "reverse", "proximity", "scrambled", "frozen"):
        plan = plans[name]
        position = np.take_along_axis(plan.argsort(axis=1), best, axis=1)
        # For each reversed pair i<j, the earlier candidate loses its weight
        # advantage for one question. Equal probabilities cost nothing to swap.
        inverted = np.triu(position[:, :, None] > position[:, None, :], 1)
        excess = (inverted*(mass[:, :, None]-mass[:, None, :])).sum(axis=(1, 2))
        cost = np.sum((position+1)*mass, axis=1)
        require(np.max(abs(cost-optimal-excess)) < 1e-12, "inversion identity")
        out[name] = dict(first_diff=int((plan[:, 0] != best[:, 0]).sum()),
                         order_diff=int((plan != best).any(axis=1).sum()),
                         inversions=int(inverted.sum()), histories=len(plan),
                         mean_excess=float(excess.mean()),
                         gap_per_inversion=float(excess.sum()/inverted.sum()),
                         fraction_savings=float((8-cost.mean())/(8-optimal.mean())))
    return dict(tier="PRELIMINARY / EXPLORATORY", post_run=True,
                pulse_preserves_bond_order=True, versus_posterior=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    target = ROOT/"diagnostic.json"
    content = encode(diagnose())
    if parser.parse_args().write:
        target.write_text(content)
    require(content == target.read_text(), "diagnostic drift")
    print(content, end="")
