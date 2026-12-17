"""Separate the hidden reference calculation from the two-scalar instrument."""
import numpy as np

from ..living.run import read
from ..living.study import require
from ..strength_time import score as prior
from ..strength_time.quiet import winding, raw, flow
from ..turn_code import study as u
from . import study as s

peak = u.rot.peak


def measurements(y, z, outside, mean):
    return {key: dict(local=s.estimate(y, z, eps), outside=s.estimate(y, outside, eps),
                      fixed=s.estimate(y, 1., eps, True), mean=s.estimate(y, mean, eps))
            for key, eps in s.ERRORS.items()}


def observations(data, name, w, pre, end, values, metrics, index):
    sites = np.repeat(data["sites"], len(u.PATTERNS), axis=0)
    stages = [pre["K"][-1, u.fork(1)], end["K"][0], end["K"][-1]]
    require(all(np.min(flow(k)) > 0 for k in stages), "rate branch")
    offsets = np.array([winding(k, sites, 32) for k in stages])
    metrics["quadrature"] = peak(offsets-[winding(k, sites, 16) for k in stages])
    metrics["drift"] = max(peak(offsets[0]-offsets[1]),
                           peak((offsets[0]-offsets[2])[data["patterns"][:, 1] == 0]))
    require(max(metrics["quadrature"], metrics["drift"]) < 1e-9, "quiet motion")
    start = raw(stages[0], sites)
    rows = []
    for i, (first, second) in enumerate(u.PATTERNS):
        y, z, outside, mean = map(float, values[0, i, :4])
        obs = measurements(y, z, outside, mean)
        kind = ("active" if first and second else "early" if first else
                "late" if second else "silence")
        h0, idle, h = map(float, offsets[:, i])
        if kind == "silence":
            require(abs(h) < 1e-12 and abs(y) < 1e-12, "silence")
        rows.append(dict(id=index+i, birth=name, wait=w, signs=[first, second], kind=kind,
                         H0=h0, idle=idle, H=h, y0=float(start[i]), y=y, z=z,
                         outside=outside, mean=mean, read=obs))
    return rows


def summary(folder):
    data = read(folder, "design")
    require(all(np.array_equal(data[k], v) for k, v in s.design().items()), "design")
    rows = {"live": [], "fine": []}
    checks = {}
    for mode, name, initial, waits in s.arms():
        key = mode+"_"+name
        pre = read(folder, "prefix_"+key)
        checks[key] = dict(prefix=prior.check_prefix(data, mode, initial, waits, pre), ends={})
        for w in waits:
            end = read(folder, key+f"_{w}")
            metrics, vals = prior.audit(data, mode, w, pre, end)
            checks[key]["ends"][str(w)] = metrics
            if mode in rows:
                rows[mode].extend(observations(data, name, w, pre, end, vals, metrics, len(rows[mode])))
            if mode == "live":
                fine = read(folder, f"fine_{name}_{w}")
                metrics["max_K"] = peak(end["K"][-1]-fine["K"][-1])
                require(metrics["max_K"] < 1e-6, "K refinement")
            if mode in ("frozen", "double"):
                require(peak(vals[:, :, 0]) < 1e-12 and
                        peak(winding(end["K"][-1], np.repeat(data["sites"], len(u.PATTERNS), 0), 32))
                        < 1e-12, "static trace")
    results = {k: s.evaluate(v) for k, v in rows.items()}
    diff = {k: max(abs(r[k]-f[k]) for r, f in zip(rows["live"], rows["fine"], strict=True))
            for k in ("y", "z", "outside", "mean", "H", "H0")}
    require(max(diff[k] for k in ("y", "z", "outside", "mean")) < 1e-6 and
            max(diff["H"], diff["H0"]) < 1e-5, "reading refinement")
    for key in ("early", "late", "active", "retrospective"):
        for level in s.ERRORS:
            a, b = [v[key][level] for v in results.values()]
            require(a["verdict"] == b["verdict"] and a["beats_raw"] == b["beats_raw"] and
                    all(a[k]["feasible"] == b[k]["feasible"] for k in ("raw", "both")) and
                    all(a["arms"][k]["protected"] == b["arms"][k]["protected"]
                        for k in a["arms"]), "unstable panel")
    return dict(tier="PRELIMINARY / EXPLORATORY", checks=checks, refinement=diff,
                rows=rows, results=results)
