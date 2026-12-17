"""Reconstruct all decisions from checkpoints, instantaneous velocities and sensor errors."""
import numpy as np

from ..dimensions import study as rot
from ..living.study import require
from .study import NAMES, PRIMARY, NOISE, SCALE, design, circulation

peak = rot.peak


def read(y, cues):
    # Reuse the original unaddressed reader, with normalized outputs.
    sign, site, _ = rot.decode(y.reshape(-1, y.shape[-1])*SCALE, cues.reshape(-1, 2))
    return np.stack((site, sign), axis=-1).reshape(*cues.shape[:-1], 2).astype(int)


def margins(y, sites, signs):
    """Signed native response and sharp radii for componentwise bounded errors."""
    target = np.take_along_axis(y, sites[..., 2:3], axis=-1)[..., 0] * signs
    outside = np.abs(y)
    np.put_along_axis(outside, sites, -1., axis=-1)
    rival = outside.max(axis=-1)
    return target, rival, (target-rival-rot.FLOOR)/2, target-rot.FLOOR


def audit(data, raw):
    n, size = len(data["table"]), len(data["group"])
    mirror = data["mirror"]
    identity = rot.initial(len(mirror), n)
    checks, signals = {}, {}
    sites = data["triangles"][data["jobs"][:size,:2]]
    for mode, items in raw.items():
        q, k, F = (items[key] for key in ("q","K","F"))
        require(np.all(k > 0) and peak(rot.dot(q,q)-1) < 1e-12, "outside domain")
        require(np.all(q[[0,7,8,15]] == identity), "not reset")
        if mode in ("frozen","double"):
            require(np.all(k == (1. if mode == "frozen" else 2.)), "fixed K drift")
        else:
            require(np.all(np.max(np.abs(k[-1]-1), axis=1) > 0), "stationary writer")
        delta = np.diff(F, axis=0)
        work = delta[[0,2,4,6,8,10,12,14]]
        autonomous = delta[[1,3,5,7,9,11,13]]
        transposed = k.reshape(*k.shape[:2], n,n).swapaxes(-1,-2).reshape(k.shape)
        checks[mode] = dict(min_free_change=float(autonomous.min()), min_K=float(k.min()),
                            max_norm_error=peak(rot.dot(q,q)-1), mean_external=work.mean(axis=1).tolist(),
                            mirror_work=peak(work-work[:,mirror]), transpose=peak(k[:,mirror]-transposed))
        require(autonomous.min() >= -1e-9, "free capital fell")
        require(max(checks[mode]["mirror_work"],checks[mode]["transpose"]) < 1e-9, "mirror")
        direct = circulation(sites, np.repeat(k[-1,:size,None,:], 2, axis=1))
        require(peak(direct-items[mode+"_direct"]) < 1e-12, "circulation")
        for key in items:
            if key.endswith("_v"):
                arm = key[:-2]
                signals[arm] = items[key]/SCALE
                expected = np.zeros_like(signals[arm])
                np.put_along_axis(expected, sites[...,2:], items[arm+"_direct"][...,None], axis=2)
                checks[arm+"_formula_error"] = peak(signals[arm]-expected)
                require(checks[arm+"_formula_error"] < 1e-9, "perpendicular formula")
    signals["isolated"] = np.stack((signals["early"][:,0],signals["late"][:,1]),axis=1)
    checks["refine_isolated"] = peak(signals["isolated"]-signals["fine_isolated"])
    checks["refine_K"] = peak(raw["fine"]["K"][-1]-raw["live"]["K"][-1])
    checks["refine_read"] = peak(signals["fine"]-signals["live"])
    require(max(checks["refine_K"], checks["refine_read"], checks["refine_isolated"]) < 1e-6, "step refinement")
    checks["transfer_work"] = {k[:-4]:float((v-raw["live"]["F"][-1,:size,None]).mean())
                               for k,v in raw["live"].items() if k.endswith("_pre")}
    checks["read_work"] = {k[:-5]:float((v[k]-v[k[:-4]+"pre"]).mean())
                           for v in raw.values() for k in v if k.endswith("_post")}
    return checks, signals


def totals(hits):
    return [int(hits[...,0].sum()), int(hits[...,1].sum()), int(hits.all(axis=-1).sum())]


def summarize(data, raw):
    require(all(np.array_equal(data[k],v) for k,v in design().items()), "design")
    checks, y = audit(data, raw)
    group = data["group"]
    jobs = data["jobs"][:len(group)]
    sites, signs = data["triangles"][jobs[:,:2]], jobs[:,2:]
    cues, targets = sites[:,:,:2], sites[:,:,2]
    truth = np.stack((targets,signs),axis=2)
    y["sum"] = y["early"] + y["late"] - y["quiet"]
    decisions = {arm: read(v, cues) for arm,v in y.items()}
    # A last-value register per ordered cue, with the product table for site lookup.
    register = []
    for pair, labels in zip(cues, signs):
        latest = dict(zip(map(tuple, pair), labels))
        register.append([[data["table"][i,j], latest[i,j]] for i,j in pair])
    decisions["register"] = np.asarray(register)
    correct = {k: (d == truth).all(axis=-1) for k,d in decisions.items()}
    nulls = ("quiet","frozen","double","mean","averaged")
    require(all(np.all(decisions[k][...,0] == -1) for k in nulls), "control signal")
    opposite = np.where(group[:,None] == NAMES.index("repeat"), [-1,-1], [-1,1])
    require(peak(y["live"]*opposite[...,None]-y["flip_first"]) < 1e-9, "selective reversal")
    require(max(peak(y["donor"]+y["live"]), peak(y["transpose"]+y["live"])) < 1e-9,
            "global reversal")
    # Multiple queries from one final snapshot. Noise is shared by physical cue.
    errors = data["noise"][jobs[:,:2]]
    noise_cues = np.broadcast_to(cues[:,:,None,:], (*errors.shape[:-1],2))
    ms = {k:margins(v,sites,signs) for k,v in y.items()}
    sweep = {}
    for eps in NOISE:
        counts = {}
        for name in ("live","fine","isolated","sum","averaged"):
            pred = read(y[name][:,:,None,:]+eps*errors, noise_cues)
            hit = (pred == truth[:,:,None,:]).all(axis=-1).transpose(0,2,1)
            counts[name] = hit
        sweep[str(eps)] = {
            label: dict(guaranteed=totals(ms["live"][2][mask] > eps),
                        known_site=totals(ms["live"][3][mask] > eps),
                        alone=totals(ms["isolated"][2][mask] > eps),
                        joint_loss_vs_alone=int(np.sum((ms["isolated"][2][mask]>eps).all(axis=1)
                                                       & ~(ms["live"][2][mask]>eps).all(axis=1))),
                        sampled={k:totals(v[mask]) for k,v in counts.items()})
            for label,mask in subsets(group,signs)}
    m,rival,blind,known = ms["live"]
    isolated = ms["isolated"][0]
    history = []
    for i, row in enumerate(jobs):
        history.append(dict(index=i, group=NAMES[group[i]], triangles=row[:2].tolist(),
                            signs=signs[i].tolist(), signed=m[i].tolist(),
                            alone=isolated[i].tolist(), rival=rival[i].tolist(),
                            blind_limit=blind[i].tolist(), known_limit=known[i].tolist(),
                            predictions={arm:d[i].tolist() for arm,d in decisions.items()}))
    groups = {}
    for name, mask in subsets(group, signs):
        same_choice = np.all(decisions["live"][mask] == decisions["sum"][mask],axis=2)
        live = correct["live"][mask]
        stable = all(np.array_equal(decisions[coarse][mask], decisions[fine][mask])
                     and np.array_equal(ms[coarse][2][mask]>PRIMARY, ms[fine][2][mask]>PRIMARY)
                     for coarse,fine in (("live","fine"),("isolated","fine_isolated")))
        groups[name] = dict(histories=int(mask.sum()), exact={k:totals(v[mask]) for k,v in correct.items()},
                            sum_agrees=int(same_choice.sum()), max_sum_error=peak((y["sum"]-y["live"])[mask]),
                            min_signed=m[mask].min(axis=0).tolist(),
                            min_alone=isolated[mask].min(axis=0).tolist(),
                            min_blind_limit=blind[mask].min(axis=0).tolist(),
                            stable=stable, clean=bool(live.all()), robust=bool(stable and
                            np.all(blind[mask]>PRIMARY) and np.all(ms["isolated"][2][mask]>PRIMARY)))
    return dict(tier="PRELIMINARY / EXPLORATORY", checks=checks, groups=groups, sweep=sweep, rows=history,
                primary=groups["apart"]["robust"], shared=groups["shared"]["robust"])


def subsets(group, signs):
    for i,name in enumerate(NAMES[:-1]):
        yield name, group == i
    yield "shared", (group>0)&(group<4)
    yield "repeat_same", (group==4)&(signs[:,0]==signs[:,1])
    yield "repeat_opposed", (group==4)&(signs[:,0]!=signs[:,1])
