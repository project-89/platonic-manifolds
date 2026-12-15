"""Read-only verification. Pass checkpoint ZIPs in execution order, last report cumulative."""
import hashlib, io, json, sys, zipfile
from pathlib import Path
import numpy as np

ENDPOINTS = ("state", "raw_name", "gain")
ROUTES = ("live", "fixed", "fp", "zeronn", "random")
BOOT = np.random.default_rng(891584).integers(0, 21, (10000, 21))
# Use multiplicities in each shared whole-triple resample, independent of score indexing.
COUNTS = np.stack([(BOOT == i).sum(1) for i in range(21)], axis=1)
D = []

def require(condition, label):
    if not condition:
        raise ValueError(label)

def check_interval(triples, ref, label):
    outcomes = (COUNTS * triples[None,:]).sum(1) / 21
    expected = np.array([ref[k] for k in ("mean","low","high")])
    actual = np.r_[sum(triples) / 21, np.percentile(outcomes, [2.5,97.5])]
    error = abs(actual-expected).max()
    require(error < 2e-12, (label, actual, expected))
    D.append(float(error))

def fetch(name):
    p = Path(name)
    if p.is_dir():  # Local control
        data = (p/"scores.npz").read_bytes()
        meta = json.loads((p/"run.json").read_bytes())
        report = json.loads((p.parent/"mps_report.json").read_bytes())
    else:
        with zipfile.ZipFile(p) as archive:
            data = archive.read("scores.npz")
            meta = json.loads(archive.read("run.json"))
            report = json.loads(archive.read("progress.json"))
    require(hashlib.sha256(data).hexdigest() == meta["scores_sha256"], "scores digest")
    with np.load(io.BytesIO(data)) as s:
        arms = s["arms"].tolist()
        state, logp, lengths, ids = (s[k] for k in ("scores","token_logp","lengths","ids"))
    require(len(set(arms)) == len(arms) == 22 and state.shape == (22,21,3,3), "arm schema")
    require(np.isfinite(state).all() and np.isfinite(logp).all(), "nonfinite")
    require(np.array_equal((ids>=0).sum(2),lengths), "token mask")
    # Independently take exactly the scored prefix of each answer.
    raw = np.empty_like(state, dtype=float)
    for j,k in np.ndindex(21,3):
        width = int(lengths[j,k])
        raw[:,j,:,k] = logp[:,j,:,k,:width].mean(-1,dtype=float)
    base = raw[arms.index("unpatched"),:,0,:]
    require(np.all(raw[arms.index("unpatched")]==base[:,None,:]), "host row equality")
    credit = {}
    for task,table in zip(ENDPOINTS, (state,raw,raw-base[None,:,None,:])):
        eps = 1e-10 if task=="state" else 1e-6
        by_arm = {}
        for name, cells in zip(arms,table):
            if task=="state" and name in ("named","unpatched"):
                continue
            correct = np.zeros(21)
            for j,donor in np.ndindex(21,3):
                row = cells[j,donor]
                top = row.max() - row <= eps
                if top[donor]:
                    correct[j] += 1/top.sum()
            by_arm[name] = correct / 3
        credit[task] = by_arm
    return meta, credit, ids, report

def run(paths):
    require(paths, "provide one or more checkpoint ZIPs")
    all_scores = {}
    metadata = {}
    for path in paths:
        m,s,ids,r = fetch(path)
        k = m["size"]
        require(k not in all_scores, "duplicate size")
        identity = [m["bundle_sha256"],m["precision"],m["device"],m.get("gpu"),m["versions"]]
        if not all_scores:
            first, candidates = identity, ids
        require(first == identity and np.array_equal(candidates,ids), "input/backend mismatch")
        checks = m["checks"]
        require(all(checks[t] == 0 for t in ("before","head","noop","prefix")) and checks["zero_change"]>0, "native checks")
        all_scores[k],metadata[k] = s,m
    require(r["bundle_sha256"]==first[0] and set(r["models"]) == set(all_scores), "last progress panel")
    require([r[k] for k in ("seed","draws","triples","rows_per_model")] == [891584,10000,21,63], "denominators")
    ordered = sorted(all_scores,key=float)
    for k in ordered:
        ref = r["models"][k]
        require(all(ref[t]==metadata[k][t] for t in ("cut","commit","device","scores_sha256")), "provenance")
        for task,v in all_scores[k].items():
            dest = ref[task]
            require(set(dest["arms"])==set(v), "arm coverage")
            for arm,row in v.items():
                result = dest["arms"][arm]
                check_interval(row,result,(k,task,arm))
                if arm in ROUTES:
                    for ctrl in ("donor","shuffle"):
                        check_interval(row-v[arm+"_"+ctrl],result["vs_control"][ctrl],(k,task,arm,ctrl))
            for a,b in (("live","fixed"),("live","fp"),("zeronn","random")):
                check_interval(v[a]-v[b],dest[a+"_"+b],(k,task,a,b))
            print(k,task,"live/wrong/shuffle/ECFP4/ZeroNN",*[round(v[a].mean()*63,4) for a in ("live","live_donor","live_shuffle","fp","zeronn")])
    scale = r["largest_minus_smallest"]
    if len(ordered)==1:
        require(scale is None,"single size")
    else:
        lo,hi = ordered[0],ordered[-1]
        require((scale["smallest"],scale["largest"]) == (lo,hi),"size endpoints")
        for task in ENDPOINTS:
            x,y = all_scores[lo][task],all_scores[hi][task]
            change = y["live"]-x["live"]
            net = (y["live"]-y["live_donor"])-(x["live"]-x["live_donor"])
            check_interval(change,scale[task]["live"],(task,"scale"))
            check_interval(net,scale[task]["live_over_donor"],(task,"scale controlled"))
            print(task, "large-small live & net pp",round(change.mean()*100,4),round(net.mean()*100,4))
    print(f"PASS {len(paths)} sizes, {len(D)} mean/interval checks, max error {max(D):.3g}")

if __name__=="__main__":
    run(sys.argv[1:])
