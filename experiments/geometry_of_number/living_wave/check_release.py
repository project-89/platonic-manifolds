"""Practice-only check of the local jerk prediction and loss identity."""
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_wave import PRACTICE, SITE
from run import p, s, encode, flow


def check():
    e, d = s.listen(PRACTICE)
    c = p.grid("live")[13]
    release, _ = p.assimilate(e, c)
    quiet = np.zeros_like(release[0])
    eta, leak = p.rates(c)
    _, drift = flow.rhs(p.B, release[0], release[2], eta, 2/leak)
    predicted = -(drift * np.sin(release[0] @ p.B.T)) @ p.B
    frozen = replace(c, kind="frozen", knob=0.)
    records = []
    for h in (.04, .02, .01, .005):
        a, _ = p.step(release, quiet, c, h)
        b, _ = p.step(release, quiet, frozen, h)
        estimate = (a[0]-b[0]) * (6/h**3)
        error = np.linalg.norm(estimate-predicted) / np.linalg.norm(predicted)
        records.append(dict(step=h, relative_error=float(error)))
    errors = [r["relative_error"] for r in records]
    if not (errors[-1] < .02 and np.all(np.diff(errors) < 0)):
        raise ValueError("No convergence in the practice-scale release contrast")
    y = s.decay(d, SITE)
    live, cut = [p.quiet(release, model, SITE)[0] for model in (c, frozen)]
    ds = live-cut
    cost = (ds**2).sum(axis=1)
    correction = 2*((y-cut)*ds).sum(axis=1)
    gain = ((y-cut)**2 - (y-live)**2).sum(axis=1)
    np.testing.assert_allclose(gain, correction-cost, atol=2e-15, rtol=1e-13)
    return dict(practice_seeds=PRACTICE, site=SITE, steps=records,
                max_gain_residual=float(np.max(abs(gain-correction+cost))))


if __name__ == "__main__":
    sys.stdout.buffer.write(encode(check()))
