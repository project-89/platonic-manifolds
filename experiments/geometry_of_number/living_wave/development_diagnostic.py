"""Post-run descriptive diagnostics on development pulses only. No reselection.

The privileged fork overwrites estimated position and velocity at release
with private simulator values. It is ineligible for every performance claim.
"""
import json
import sys
from dataclasses import replace
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import OUT, encode, p, s, loss


def breakdown(y, prediction, strong, nominal):
    error = loss(prediction, y)
    change = (prediction-nominal)**2
    return dict(mean=float(error.mean()), weak=float(error[~strong].mean()),
                strong=float(error[strong].mean()), losses=error.tolist(),
                rms_deviation_from_fixed=float(np.sqrt(change.mean())))


def diagnostic():
    dev = json.loads((OUT / "development.json").read_bytes())
    if [row["seed"] for row in dev["rows"]] != list(s.DEV):
        raise ValueError("Use development data only")
    e, device = s.listen(s.DEV)
    truth = s.decay(device, s.DEV_SITE)
    strong = np.array([r["amplitude"] == .48 for r in device.rows])

    def selected(family):
        grid = dev["arms"][family]
        return p.Config(**grid["candidates"][grid["selected_index"]]["params"])

    def set_motion(release, exact):
        state = release.copy()
        if exact:
            state[:2] = device.release
        return state

    def forecast(state, config):
        return p.quiet(state, config, s.DEV_SITE)[0]

    c = selected("live")
    fixed = p.Config("frozen", c.k0, c.drag)
    release, _ = p.assimilate(e, c)
    frozen_release, _ = p.assimilate(e, fixed)
    elastic = selected("elastic")
    elastic_release, _ = p.assimilate(e, elastic)
    summary = {}
    for label, exact in (("observer", False), ("privileged", True)):
        nominal = forecast(set_motion(frozen_release, exact), fixed)
        fork = set_motion(release, exact)
        reset = fork.copy()
        reset[2].fill(c.k0)
        preds = dict(live=forecast(fork, c), cut=forecast(fork, fixed),
                     erase=forecast(reset, fixed), frozen_match=nominal,
                     elastic=forecast(set_motion(elastic_release, exact), elastic))
        if exact:
            np.testing.assert_array_equal(preds["erase"], nominal)
        summary[label] = {k:breakdown(truth, y, strong, nominal) for k,y in preds.items()}
    np.testing.assert_allclose(summary["observer"]["live"]["losses"],
        dev["arms"]["live"]["candidates"][dev["arms"]["live"]["selected_index"]]["loss"],
        rtol=0, atol=0)
    # Is the edge of the tuning grid relevant? Same k0, drag, observer and device,
    # no further optimization, no use of the test distribution or its outcomes.
    curve = {}
    reference = forecast(frozen_release, fixed)
    for kind in ("live", "rational"):
        points = []
        for tau in (2., 5., 12., 24., 48., 96., 192., 384.):
            config = replace(c, kind=kind, knob=tau)
            y = p.predict(e, config, s.DEV_SITE)
            eta, leak = p.rates(config)
            points.append(dict(tau=tau, initial_response=eta*leak*c.k0,
                               **breakdown(truth, y, strong, reference)))
        curve[kind] = points
    return dict(scope="PRELIMINARY / EXPLORATORY. Post-run development only. No new selection.",
                seeds=list(s.DEV), site=s.DEV_SITE, nominal_k=c.k0, drag=c.drag,
                strong=int(strong.sum()), release_intervention=summary, time_sensitivity=curve)


if __name__ == "__main__":
    sys.stdout.buffer.write(encode(diagnostic()))
