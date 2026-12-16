"""Post-run illustrations and residual check on saved data, outside the locked gate."""
import json
from unittest.mock import patch

import numpy as np
from scipy.optimize import lsq_linear, nnls

from ..living.study import require
from ..living.worlds import incidence, projector
from . import reader
from .measure import predict
from .run import OUTPUT, unpack


def inspect(panel):
    seed = panel["seed"]
    data = unpack((OUTPUT/"run"/f"{seed}.npz").read_bytes())
    B = incidence(panel["n"], data["visible"])
    discrepancies = []

    def measured(A, b, **kwargs):
        # Record the production result verbatim and leave every decision alone.
        weights, reported = nnls(A, b, **kwargs)
        actual = float(np.linalg.norm(A @ weights - b))
        if abs(actual - reported) > 1e-8:
            fit = lsq_linear(A, b, bounds=(0, np.inf), method="bvls", max_iter=kwargs["maxiter"])
            require(fit.success, "independent cone fit")
            discrepancies.append((seed, reported, actual, float(np.linalg.norm(fit.fun))))
        return weights, reported

    with patch.object(reader, "nnls", measured):
        answers, _, _ = predict(B, data, data["noise"])
    for arm, result in answers.items():
        for field in ("axes", "counts"):
            require(np.array_equal(result[field], data[arm+"_"+field]), "decision drift")
    for arm in ("fixed", "strong", "matched", "direct"):
        for field in ("axes", "counts"):
            require(np.array_equal(data[arm+"_"+field], data["live_"+field]), "control difference")

    if seed == 1612011:
        x = data["live_x"][-1]
        signal = (x[1:16] - x[16:31]).T / .04
        plus, minus = data["noise"][-1]
        u, s, _ = np.linalg.svd(signal + 2e-5*(plus-minus)/.04)
        lengths = np.linalg.norm(u[:, s >= .90], axis=1)
        print("Illustration", seed, data["live_axes"], data["live_rays"],
              lengths[[14, 7, 12]]/lengths[14], data["live_counts"][[1, 12]])
    if discrepancies:
        require(panel["mask"] == "sparse", "unexpected nonsparse discrepancy")
        all_arms = discrepancies
        discrepancies = []
        with patch.object(reader, "nnls", measured):
            reader.read(projector(B)[0])
        require(all_arms == discrepancies, "unexpected discrepancy outside direct")
    return discrepancies


if __name__ == "__main__":
    rows = json.loads((OUTPUT/"run"/"report.json").read_bytes())["panels"]
    gaps = [item for panel in rows for item in inspect(panel)]
    print("Final selected axes and counts match all four controls in", len(rows), "panels")
    print("Sparse direct residuals differing by more than 1e-8")
    print("seed, reported, recomputed, independent BVLS")
    for gap in gaps:
        print(*gap)
