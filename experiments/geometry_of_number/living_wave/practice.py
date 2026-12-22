"""Disclose the practice checks, including mid-grid smoke scores, before locking."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run
from run import p, s, flow
from test_wave import PRACTICE, SITE


if __name__ == "__main__":
    e, d = s.listen(PRACTICE)
    target = s.decay(d, SITE)
    half, finer = s.listen(PRACTICE, 32)
    records = {}
    for i in (0, 1, 2, 12, 13, 14, 24, 25, 26):
        c = p.grid("live")[i]
        arms, diag, _, _ = p.interventions(e, c, SITE, flow.capital)
        run.physics(diag)
        records[i] = dict(pulse_residual=diag["pulse_residual"].tolist(),
                          peak_differences=abs(arms["live"]-p.predict(e,c,SITE,4)).max(axis=1).tolist())
        if i == 13:
            for name in p.FAMILIES:
                arms[name] = p.predict(e, p.grid(name)[13], SITE)
            rows = run.raw_rows(d, target, arms, diag)
    sys.stdout.buffer.write(run.encode(dict(site=SITE, practice_rows=rows, checks=records,
        max_source_step_change=float(abs(target-s.decay(finer, SITE, 32)).max()),
        max_sensor_step_change=float(abs(e.observed-half.observed).max()))))
