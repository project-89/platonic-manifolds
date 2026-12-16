"""Read measurements back from trial arrays. No solver runs in the scoring path."""
import numpy as np

from .study import EPS, require
from .worlds import incidence, projector, role_distances

ARMS = ("live", "fixed", "matched", "strong", "shuffled")


def maxabs(x):
    return float(np.max(np.abs(x)))


def health(raw, arms):
    return dict(min_capital_increment=min(float(np.diff(raw[a+"_F"], axis=0).min()) for a in arms),
                min_rate=min(float(raw[a+"_rate"].min()) for a in arms),
                min_strength=min(float(raw[a+"_k"].min()) for a in arms))


def healthy(row):
    return row["min_capital_increment"] >= -1e-9 and row["min_rate"] >= 0 and row["min_strength"] > 0


def sym_summary(raw):
    B = incidence(len(raw["alpha"]), raw["rows"])
    out = health(raw, ("live", "fixed", "fine"))
    gaps = []
    for a in ("live", "fixed"):
        x, y = np.split(raw[a+"_x"], 2, axis=1)
        gaps.extend([maxabs(y-x-raw["alpha"]), maxabs(np.cos(x@B.T)-np.cos(y@B.T))])
        for key in ("k", "F"):
            l, r = np.split(raw[a+"_"+key], 2, axis=1)
            gaps.append(maxabs(l-r))
    out["paired_gap"] = max(gaps)
    out["refinement_gap"] = max(maxabs(raw["live_"+k]-raw["fine_"+k]) for k in ("x","k"))
    fd = (raw["plus"]-raw["minus"])/(2*raw["h"])
    out["rate_relative_gap"] = maxabs((fd-raw["live_rate"][0])/(1+raw["live_rate"][0]))
    out["pass"] = (healthy(out) and out["paired_gap"] <= 1e-8 and
                   out["refinement_gap"] <= 1e-5 and out["rate_relative_gap"] <= 1e-7)
    return out


def derivative(series):
    """Input [time,trial,observable]. Output [time,observable,site]."""
    pos, neg, pos2, neg2 = np.split(series[:, 1:], 4, axis=1)
    coarse = (pos-neg).transpose(0, 2, 1)/(2*EPS[0])
    fine = (pos2-neg2).transpose(0, 2, 1)/(2*EPS[1])
    return coarse, fine, (4*fine-coarse)/3


def spectral(B, tau):
    values, vectors = np.linalg.eigh(B.T@B)
    return (vectors[None]*np.exp(-np.outer(tau, values))[:, None, :]) @ vectors.T


def residual(chart, pairs):
    lhs = chart[pairs[:, 0]] + chart[pairs[:, 1]]
    return np.linalg.norm(lhs[:, None, :] - chart[None, :, :], axis=-1)


def grade(d, truth, forced=False):
    """A unique nearest answer need not have zero residual."""
    require(np.isfinite(d).all(), "Nonfinite score")
    limits = 1e-9 if forced else d.min(1, keepdims=True) + 1e-8
    hit = d <= limits
    count = hit.sum(1)
    prediction = np.where(count == 1, hit.argmax(1), -1)
    return dict(n=len(prediction), correct=int((prediction == truth).sum()),
                ties=int((count > 1).sum()), absent=int((count == 0).sum()),
                accuracy=float((prediction == truth).mean()))


def probe_summary(raw, toy=False):
    rows = raw["rows"] if toy else raw["train"]
    n = raw["live_x"].shape[-1]
    B = incidence(n, rows)
    P, null, gap = projector(B)
    arms = ("live", "fixed", "matched", "strong", "fine") if toy else ARMS
    out = dict(nullity=null, gap=gap, **health(raw, arms))
    out["work_min"] = float((raw["live_F"][0] - raw["live_F"][0, 0]).min())
    out["work_max"] = float((raw["live_F"][0, 1:] - raw["live_F"][0, 0]).max())
    out["max_angle"] = max(maxabs(raw[a+"_x"]) for a in arms)
    out["quiet_motion"] = max(maxabs(raw[a+"_x"][:,0]) for a in arms)
    out["living_change"] = float(np.mean(raw["live_k"][-1,0]-1))
    out["fixed_change"] = max(maxabs(raw[a+"_k"]-raw[a+"_k"][0]) for a in ("fixed","matched","strong"))
    out["max_tangent_error"] = 0.
    out["max_halving_gap"] = 0.
    out["steps"] = {a: int(raw[a+"_steps"][-1]) for a in arms}
    out["trajectories_per_arm"] = int(raw["live_x"].shape[1])
    charts = {}
    for a in arms:
        operator = incidence(n, raw["shuffled"]) if a == "shuffled" else B
        coarse, fine, charts[a] = derivative(raw[a+"_x"])
        exact = spectral(operator, raw[a+"_tau"][:, 0])
        out["max_tangent_error"] = max(out["max_tangent_error"], maxabs(charts[a]-exact))
        out["max_halving_gap"] = max(out["max_halving_gap"], maxabs(fine-coarse))
    # Incidence times measured phases gives the signed product errors at every checkpoint.
    errors = raw["live_x"] @ B.T
    cosine = derivative(np.cos(errors))[2].transpose(0, 2, 1)
    out["cosine_response"] = maxabs(cosine)
    out["matched_gap"] = maxabs(charts["live"]-charts["matched"])
    out["clock_gap"] = maxabs(raw["live_tau"][:,0]-raw["matched_tau"][:,0])
    out["endpoint_error"] = maxabs(charts["live"][-1]-P)
    out["pass"] = (healthy(out) and out["max_angle"] <= .021 and out["quiet_motion"] <= 1e-12
                   and out["living_change"] > .1 and out["fixed_change"] == 0
                   and out["max_tangent_error"] <= 1e-5 and out["max_halving_gap"] <= 1e-4
                   and out["matched_gap"] <= 1e-5 and out["clock_gap"] <= 1e-10
                   and out["cosine_response"] <= 1e-10)
    if toy:
        out["refinement_gap"] = maxabs(charts["live"]-charts["fine"])
        out["pass"] &= out["refinement_gap"] <= 1e-5 and out["endpoint_error"] <= 1e-5
        out["first_column"] = charts["live"][-1, :, 0].tolist()
        if "control_x" in raw:
            out["external_control_motion"] = maxabs(raw["control_x"]-raw["control_x"][0])
            out["pass"] &= out["external_control_motion"] <= 1e-10
        return out

    pairs, truth = raw["test"][:, :2].copy(), raw["test"][:, 2]
    out["silent"] = grade(residual(raw["live_x"][-1, 0, :, None], pairs), truth)
    out["roles"] = grade(role_distances(n, rows, pairs), truth)
    out["forced"] = grade(residual(P, pairs), truth, forced=True)
    out["pass"] &= out["forced"]["correct"]+out["forced"]["absent"] == len(truth)
    out["motion"] = []
    charts["cosine"] = cosine
    charts["signed_error"] = derivative(np.sin(errors))[2].transpose(0, 2, 1)
    charts["direct"] = spectral(B, raw["live_tau"][:, 0])
    for i, t in enumerate(raw["live_times"]):
        scores = {a: grade(residual(chart[i], pairs), truth) for a, chart in charts.items()}
        out["motion"].append(dict(t=float(t), tau=float(raw["live_tau"][i, 0]), scores=scores))
    return out


def aggregate(trials):
    """Equal weighting over masks separately per shape and budget."""
    def means(cells):
        return dict(accuracy=float(np.mean([c["accuracy"] for c in cells])),
                    correct=sum(c["correct"] for c in cells), n=sum(c["n"] for c in cells),
                    ties=sum(c["ties"] for c in cells), absent=sum(c["absent"] for c in cells))
    rows = [rec["readout"] for rec in trials]
    summary = dict(masks=len(rows), passed=all(u["pass"] for u in rows),
                   silent=means([u["silent"] for u in rows]),
                   forced=means([u["forced"] for u in rows]), roles=means([u["roles"] for u in rows]))
    summary["times"] = []
    for i, s in enumerate(rows[0]["motion"]):
        measures = {a: means([u["motion"][i]["scores"][a] for u in rows]) for a in s["scores"]}
        summary["times"].append(dict(t=s["t"], tau=s["tau"], **measures))
    return summary
