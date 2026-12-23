"""Destructive forks on disposable copies, evaluated only after scoring."""
import numpy as np

import device as d
import observers as p
from decision import local_loss, side, rms


def verify_source(logs):
    bound = max(float(abs(logs["conditioning"][-1]).max()),
                float(abs(logs["gaps"][-1]).max()),
                *(float(abs(logs[k][-1]).max()) for k in ("rest","free","uniform_rest")))
    charge = logs["conditioning"][0].reshape(-1,3,2)
    gap = float(np.abs(charge[:,:,0]-charge[:,:,1]).max())
    if (bound > 2e-6 or gap > 1e-10 or np.any(logs["gaps"][0]!=0.)
            or not all(np.isfinite(x).all() for x in logs.values())):
        raise ValueError("Device balance, equal work or quiet gap failed")
    return dict(max_device_residual=bound, max_absorbed_work_gap=gap)


def verify_live(logs,arms,states):
    bound = max(float(abs(logs["drive"][-1]).max()),
                float(abs(logs["gaps"][:,-1]).max()),
                float(abs(logs["probe"][-1]).max()))
    gaps = logs["gaps"]
    if (bound > 1e-5 or not all(np.isfinite(v).all() for v in logs.values()) or
            np.any(gaps[:,0]!=0.) or np.any(gaps[:,2]<=0.) or np.any(gaps[:,3]<=0.)):
        raise ValueError("Live writing or power balance")
    if not np.array_equal(arms["live"],arms["restored"]):
        raise ValueError("Inverse rotation failed")
    effects = {}
    for k in ("swapped","uniform","erased","stop_at_release","stop_at_probe"):
        changes = np.abs(arms[k][:,0]-arms["live"][:,0]).reshape(len(arms[k]),-1)
        effects[k] = float(np.min(changes.max(axis=1)))
    if min(effects.values()) <= 1e-10 or np.any(np.std(states["snapshots"][2],axis=1) <= 0):
        raise ValueError("Inactive intervention")
    return dict(max_live_residual=bound,min_peak_intervention=effects)


def swaps(private, actual, states, targets, config, site):
    """Only local devices. Compare probes with all motion explicitly stopped."""
    n = len(private.rows)
    # Flattening order is device, material, conditioning side, gap.
    local = np.repeat(np.arange(3)==0,2*len(d.GAPS))
    take = np.tile(local,n)
    mp = private.params.repeat(len(d.GAPS))
    m = d.Material(*(v[take] for v in vars(mp).values()))
    truth = actual[:,take].copy()
    inferred = states["snapshots"][:,take].copy()
    y = targets["rest"][:,0]
    def pack(traces):
        return traces.reshape(n,2,len(d.GAPS),3,d.WINDOW)

    living = inferred.copy()
    living[:2] = 0.
    known = living.copy()
    known[2] = m.k*np.exp(-truth[2])
    written = truth.copy()
    written[:2] = 0.
    written[2] = -np.log(inferred[2]/config.k0)
    if written[2].min() < -1e-10:
        raise ValueError("Written softening should be nonnegative")

    live_motion = p.predict_probe(living, config, site)[0]
    using_true = p.predict_probe(known, config, site)[0]
    inputs = np.tile(d.probe(site),(1,written.shape[1],1))
    _, response, work = d.evolve(d.fork(written),inputs,m.repeat(3),d.STEPS,site)
    if np.max(abs(work[-1])) > 2e-6:
        raise ValueError("Transplant balance")
    traces = dict(live_rest=pack(live_motion),true_to_live=pack(using_true),
                  written_to_device=pack(d.readout(response)))
    # These energy jumps on clones are external and never charged to intact paths.
    changes = dict(source_overwrite=d.potential(written,m)-d.potential(truth,m),
                   live_stop=p.score(living,config)-p.score(inferred,config),
                   live_overwrite=p.score(known,config)-p.score(inferred,config))
    reference = np.exp(-truth[2]).reshape(n,2,-1,d.N)
    relative = (living[2]/config.k0).reshape(n,2,-1,d.N)
    a,b = reference[:,0]-reference[:,1],relative[:,0]-relative[:,1]
    cosine = np.sum(a*b,axis=-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1))
    ratio = np.linalg.norm(b,axis=-1)/np.linalg.norm(a,axis=-1)
    # The conditioned edge label is already public in the torque. Never take
    # a high shape cosine alone as evidence of learning from observations.
    hot = np.zeros(d.N)
    hot[(site+1)%d.N],hot[(site+5)%d.N] = -1.,1.
    forced = np.sum(a*hot,axis=-1)/(np.linalg.norm(a,axis=-1)*np.sqrt(2))
    measures = dict(cosine=cosine,forced_cosine=forced,relative_size=ratio,
                    true_size=np.linalg.norm(a,axis=-1),written_size=np.linalg.norm(b,axis=-1))
    for name,trace in traces.items():
        measures[name+"_loss"] = local_loss(trace,y)
        measures[name+"_side_rms"] = rms(side(trace))
    if not all(np.isfinite(v).all() for v in measures.values()):
        raise FloatingPointError("Degenerate swap diagnostic")
    return dict(**traces,**changes,**measures)
