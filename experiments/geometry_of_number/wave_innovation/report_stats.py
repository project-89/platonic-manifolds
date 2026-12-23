"""Descriptive distribution summaries referenced in the report. No new tests."""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import OUT, code, old_scores as s, SIDES


def read(name):
    return json.loads((OUT/(name+".json")).read_bytes())


def distributions(tag):
    scores = read(tag+"_scores")
    arms = scores["arms"]
    raw = read(tag+"_rows")
    with np.load(OUT/(tag+"_forecast_guided.npz"),allow_pickle=False) as f:
        y = s.side(f["y"][:,0])
    with np.load(OUT/(tag+"_targets.npz"),allow_pickle=False) as f:
        t = s.side(f["free"][:,0])
    tau = np.array([row["tau"] for row in raw])
    zeros = np.array(arms["zero"]["gap120"])
    live = np.array(arms["guided"]["gap120"])
    assert_close = np.testing.assert_allclose
    assert_close(s.loss(y[:,-1],t[:,-1]),live,atol=0.,rtol=0.)
    bins = []
    for lower in (3,4,5,6):
        idx = (lower<=tau)&(tau<lower+1)
        bins.append(dict(lower=lower,count=int(idx.sum()),
                         guided=float(live[idx].mean()),zero=float(zeros[idx].mean()),
                         median_amplitude_ratio=float(np.median(s.rms(y[idx,-1])/s.rms(t[idx,-1]))),
                         wins=int((live[idx]<.98*zeros[idx]).sum())))
    fields = ("side","difference_shared","difference_instant","gap120")
    def quantiles(v):
        return dict(mean=float(np.mean(v)),median=float(np.median(v)),
                    p95=float(np.quantile(v,.95)),maximum=float(np.max(v)))
    q = {name:{k:quantiles(row[k]) for k in fields} for name,row in arms.items()}
    practice = read("sine_control/"+tag+"_scores")["rows"]
    def limits(name):
        out = {}
        for side in SIDES:
            for prefix,ref in [("excess_","local"),("late_","late_scale")]:
                value = np.array(practice["arms"][name][prefix+side])
                reference = np.array(practice["source"][ref])
                out[prefix+side] = dict(count=int((value<.5*reference).sum()),
                                        ratio_of_means=float(value.mean()/reference.mean()))
        return out
    return dict(quantiles=q,tau_groups=bins,practice_control_limits={
        name:limits(name) for name in ("sine","reference","strain")})


if __name__=="__main__":
    sys.stdout.buffer.write(code(dict(tier="PRELIMINARY / EXPLORATORY",
                                      base=distributions("base"),fine=distributions("fine"))))
