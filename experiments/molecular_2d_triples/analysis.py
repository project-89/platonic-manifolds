"""I4 paired margins. The independent resampling unit is a whole drug triple."""
import json
import numpy as np

from experiments.molecular_2d_intervention.measure import interval
from experiments.molecular_2d_names.analysis import holm
from experiments.molecular_2d_names.maps import SOURCES
from .panel import ORDER, RESULTS, TIER, digest

SEED = 891584


def load_panel():
    folder = RESULTS/"panel"
    if digest(folder/"panel.json") != json.loads((folder/"lock.json").read_text())["panel"]:
        raise ValueError("Changed panel")
    p = json.loads((folder/"panel.json").read_text())
    rows = p["rows"]
    if len({r["group"] for r in rows}) != len(rows) or len(rows) != 3*len(p["triples"]):
        raise ValueError("Incomplete or overlapping groups")
    return p


def subset(panel,endpoint):
    return np.array([i for i,t in enumerate(panel["triples"])
                     if endpoint!="mechanism" or t["mechanisms"]],int)


def exact(delta):
    """Two-sided sign reversals on whole triples, using integer ticks to include ties."""
    def sums(values):
        x = np.array([0],dtype=np.int64)
        for v in values:
            x = np.concatenate([x+v,x-v])
        return x
    d = np.rint(delta*1e10).astype(np.int64)
    cutoff = abs(d.sum())
    if not cutoff:
        return 1.
    a,b = map(sums,np.array_split(d,2))
    # Symmetric positive and negative tails are disjoint here.
    count = (len(b)-np.searchsorted(np.sort(b),cutoff-a)).sum()
    return float(2*count/2**len(d))


def margins(scores):
    """Return both fixed-donor and symmetric margins, in close then far order."""
    fixed = scores[...,0,:1]-scores[...,0,1:]
    extra = np.diagonal(scores,axis1=-2,axis2=-1)[...,1:]-scores[...,1:,0]
    return fixed,fixed+extra


def extract(raw,endpoint,ix):
    data, pairs = [], []
    arms = None
    for tag in ORDER:
        with np.load(raw/(tag+"_"+endpoint+".npz")) as d:
            if arms is None:
                arms = list(map(str,d["arms"]))
            if list(d["arms"])!=arms or not np.array_equal(d["triples"],ix[:,None]*3+np.arange(3)):
                raise ValueError("Arm or group order")
            if endpoint == "state":
                fixed,_ = margins(d["scores"])
                pair = d["cosines"]
            else:
                lengths,lp = d["lengths"],d["token_logp"]
                if lp.shape != (len(arms),len(ix),3,3,lengths.max()) or np.any(lengths<1):
                    raise ValueError("Wrong likelihood shape")
                scores = lp.sum(-1,dtype=float)/lengths[None,:,None,:]
                # Remove each answer's preference in the anonymous host.
                fixed,pair = margins(scores-scores[arms.index("unpatched")])
            if fixed.shape != (len(arms),len(ix),2) or not np.isfinite([fixed,pair]).all():
                raise ValueError("Invalid margin")
            if np.any(pair[arms.index("shared")]):
                raise ValueError("Shared rows must tie")
            data.append(fixed)
            pairs.append(pair)
    return {k:(np.stack(data)[:,i],np.stack(pairs)[:,i]) for i,k in enumerate(arms)}


def score(panel,endpoint,ix,blocks):
    ts = [panel["triples"][i] for i in ix]
    labels = np.array([t["label"] for t in ts])
    chem = np.array([t["close"]-t["far"] for t in ts])
    subsets = dict(phase4=[not any(panel["rows"][i]["extension"] for i in t["ids"]) for t in ts],
                   new_donors=[t["new_donor"] for t in ts], tighter=abs(chem)<=.025,
                   close_more_similar=chem>0,far_more_similar=chem<0)
    n = len(ix)
    boot = np.random.default_rng(SEED).integers(n,size=(10000,n))
    tol = 1e-10 if endpoint=="state" else 1e-6

    def summarize_margin(m):
        q = m.mean(0)
        credits = .5+.5*np.sign(np.where(abs(m)<=tol,0.,m))
        change = m[...,1]-m[...,0]
        d = change.mean(0)
        return dict(close=interval(q[:,0],boot), far=interval(q[:,1],boot), delta=interval(d,boot),
                    credit=credits.mean((0,1)).tolist(),
                    credit_delta=interval((credits[...,1]-credits[...,0]).mean(0),boot),
                    model_delta=dict(zip(ORDER,change.mean(1).tolist())),
                    positive=int((d>tol).sum()),ties=int((abs(d)<=tol).sum()),
                    class_mean=float(np.mean([d[labels==label].mean() for label in sorted(set(labels))])),
                    sensitivity={k:dict(n=int(np.sum(mask)),mean=float(d[mask].mean()))
                                 for k,mask in subsets.items() if np.any(mask)})

    arms = {k:dict(focal=summarize_margin(a),paired=summarize_margin(b)) for k,(a,b) in blocks.items()}
    changes = {k:(v[...,1]-v[...,0]).mean(0) for k,(v,_) in blocks.items()}
    for k in SOURCES:
        arms[k]["controls"] = {ctrl:interval(changes[k]-changes[k+"_"+ctrl],boot)
                               for ctrl in ("shuffle","donor")}
    return dict(tier=TIER,triples=n,arms=arms,live_fixed=interval(changes["live"]-changes["fixed"],boot),
                live_fp=interval(changes["live"]-changes["fp"],boot),
                bridge=interval(changes["zeronn"]-changes["random"],boot))


def summarize(raw):
    panel = load_panel()
    results,family = {},{}
    for endpoint in ("state","name","mechanism"):
        ix = subset(panel,endpoint)
        blocks = extract(raw,endpoint,ix)
        results[endpoint] = score(panel,endpoint,ix,blocks)
        if endpoint!="mechanism":
            for k in ("live","zeronn"):
                m = blocks[k][0]
                family[endpoint,k] = exact((m[...,1]-m[...,0]).mean(0))
    for (endpoint,k),p in holm(family).items():
        row = results[endpoint]["arms"][k]
        same_sign = sum(v>0 for v in row["focal"]["model_delta"].values())>=2
        row.update(p_swap=family[endpoint,k],p_holm=p,screen=bool(
            p<=.05 and row["focal"]["delta"]["mean"]>0 and same_sign and
            all(ctrl["low"]>0 for ctrl in row["controls"].values())))
    return dict(tier=TIER,endpoints=results,mechanism="descriptive only",family_size=len(family),
                pre_run_bundle_sha256=digest(raw/"lock.json"))
