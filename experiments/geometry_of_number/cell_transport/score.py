"""Evaluation never supplies the target frame or hidden permutation to the integrator."""
import numpy as np
from ..cell_selection.study import frame, scores
from ..cell_selection.flow import require
from .graph import inputs, cases, SEEDS, DENSE, CASES
from .motion import grid

REFINE = (("mirror","shared"),("mirror","local"),("complement","shared"))


def measure(data,graph,samples):
    a = data["plain"]
    target = frame(data["order"])[:,:4]*np.sqrt(30)
    gram = target@target.T
    q = samples["q"]
    k = samples["k"]
    # All original relations, including those that were never neighbors in the cell.
    sim = q @ q.swapaxes(-1,-2)
    error = np.abs(sim-gram)
    row = scores(a/6,frame(data["order"]),q)
    row.update(gram=error.max(axis=(-1,-2)),gram_rms=np.sqrt(np.mean(error**2,axis=(-1,-2))),
               mean_gain=k.mean(-1),gain_sd=k.std(-1),
               agreement=np.einsum("ij,tbij->tb",data[graph],sim)/np.abs(data[graph]).sum(),
               rank_proxy=120**2/np.sum(sim*sim,axis=(-1,-2)),
               antipodal=np.mean(((q+q[:,:,data["p"]])/2)**2,axis=(2,3))*4)
    if graph=="permuted":
        g = gram[np.ix_(data["perm"],data["perm"])]
        row["own_error"] = np.max(np.abs(sim-g),axis=(-1,-2))
    return row


def check(data,graph,arm,samples,n):
    q,k,f = [samples[name] for name in ("q","k","F")]
    t = len(grid(graph))
    count = np.abs(data[graph]).sum()//2 if arm=="local" else 1
    require(q.shape==(t,n,120,4) and k.shape==(t,n,count) and f.shape==(t,n),"dimensions")
    require(np.array_equal(q[0],data["q0"][:n]) and np.all(k[0]==1),"starts")
    require(k.min()>0 and np.max(abs(np.linalg.norm(q,axis=-1)-1))<1e-10,"domain")
    shift = np.abs(k-1).max(axis=(0,2))
    require(shift.max()==0 if arm=="frozen" else shift.min()>1e-4,"plasticity")
    require(np.diff(f,axis=0).min()>-1e-6,graph+" "+arm+" capital")


def outcome(data,graph,arm,samples):
    check(data,graph,arm,samples,len(SEEDS))
    metrics = measure(data,graph,samples)
    hit = (metrics["gram"]<=.01)&(metrics["clock_error"]<=.01)
    return dict(times=grid(graph),hits=hit.sum(axis=1).tolist(),
                min_increment=float(np.diff(samples["F"],axis=0).min()),
                means={key:val.mean(1).tolist() for key,val in metrics.items()},
                final={key:val[-1].tolist() for key,val in metrics.items()})


def report(get):
    data = get("inputs")
    require(all(np.array_equal(data[key],arr) for key,arr in inputs().items()),"graph and seed")
    results = {}
    for graph,arm in cases():
        key = graph+"_"+arm
        results[key] = outcome(data,graph,arm,get(key))
    fine = {}
    for graph,arm in REFINE:
        key = graph+"_"+arm
        ref,sub = get(key),get(key+"_fine")
        check(data,graph,arm,sub,2)
        early = float(max(np.max(abs(sub[k][:5]-ref[k][:5,:2])) for k in ("q","k")))
        metrics = measure(data,graph,sub)
        late = float(max(np.max(abs(metrics[k][-1]-np.array(results[key]["final"][k][:2])))
                         for k in ("gram","smooth","uniform")))
        require(early<.001 and late<.01,key+" integration refinement")
        fine[key] = dict(early=early,late=late)
    def hits(key):
        return results[key]["hits"][-1]
    def sustained(key):
        return hits(key)>=14 and min(results[key]["final"]["mean_gain"])>1
    correct_relabel = sum(x<=.01 for x in results["permuted_shared"]["final"]["own_error"])
    tests = dict(
        exact_route=bool(sustained("complement_shared") and hits("complete_shared")<=2
                         and hits("permuted_shared")<=2 and correct_relabel>=14),
        sparse_route=bool(sustained("mirror_shared") and
                          max(hits(key+"_shared") for key in CASES if key!="mirror")<=2),
        sparse_local=bool(sustained("mirror_local") and
                          max(hits(key+"_local") for key in CASES if key!="mirror")<=2))
    return dict(tier="PRELIMINARY / EXPLORATORY",seeds=SEEDS,cases=results,tests=tests,
                refinement=fine,permuted_own_hits=correct_relabel)
