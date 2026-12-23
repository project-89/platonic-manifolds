"""Exploratory calibration only. Does not read the selection or test splits."""
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run
from run import d, p, s


def practice():
    site = d.PRACTICE_SITE
    evidence, private = d.listen(d.PRACTICE, site)
    settings = {name: p.grid(name)[22] for name in p.POLICIES + p.DIAGNOSTIC}
    settings["live"] = p.C("live", 1., .17, 96.)
    arms, states, logs = run.forecast(evidence, settings, site, p.STEPS, False, {})
    targets, actual, work = d.measure(private, site)
    physics = dict(**run.verify_source(work), **run.verify_live(logs, arms, states))
    source, metrics = s.metrics(targets, arms)
    swaps = run.swaps(private, actual, states, targets, settings["live"], site)

    def local(x):
        y = x.reshape(d.PULSE, -1, 3, 2, x.shape[-1])[:, :, 0]
        return y.reshape(d.PULSE, -1, x.shape[-1])

    local_inputs = d.Evidence(local(evidence.torque), local(evidence.observed))
    truth = targets["free"][:, 0]
    prescan = []
    for k in p.NOMINAL:
        for t in (3.5, 8., 16., 32., 64., 128., 256.):
            cfg = p.C("live", k, .17, t)
            pred = p.predict(local_inputs, cfg, site).reshape(truth.shape)
            loss = s.local_loss(pred, truth)
            prescan.append(dict(config=asdict(cfg), values=loss.tolist(),
                                mean=float(loss.mean()), median=float(np.median(loss))))
    return dict(tier="PRELIMINARY / EXPLORATORY", rows=private.rows, site=site,
                settings={k: asdict(c) for k,c in settings.items()}, physics=physics,
                prescan=prescan, **run.table(source, metrics),
                transplants={k: v.tolist() for k,v in swaps.items() if v.ndim <= 2})


if __name__ == "__main__":
    sys.stdout.buffer.write(run.encode(practice()))
