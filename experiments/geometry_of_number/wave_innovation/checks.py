"""Physics checks and non-scoring time profiles. Never used for predictions."""
import numpy as np
from scipy.special import softmax

from common import d, p
import estimator as x


def physical(arms,logs,meta):
    maximum = max(float(abs(logs[k][-1]).max()) for k in ("drive","probe"))
    maximum = max(maximum,float(abs(logs["gaps"][:,-1]).max()))
    quiet = logs["gaps"]
    if (maximum>1e-5 or not all(np.isfinite(a).all() for a in (*logs.values(),*meta.values()))
            or np.any(quiet[:,0]!=0.) or np.any(quiet[:,2:4]<=0.)
            or np.any(logs["links"]<=0.) or np.any(logs["snapshots"][2]<=0.)):
        raise ValueError("Guided balance, strength or quiet work")
    if not np.array_equal(arms["guided"],arms["restored"]):
        raise ValueError("Nonreversible bond manipulation")
    if not np.array_equal(x.gate(meta),meta["q"]):
        raise ValueError("Gate does not follow the recorded innovations")
    prob = softmax(meta["log_score"],axis=1)
    parts = np.stack([arms["filter_"+kind].reshape(-1,len(d.GAPS),3,d.WINDOW)
                      for kind in d.TYPES],axis=1)
    if not (np.array_equal(prob,meta["posterior"]) and
            np.array_equal(d.layout((prob[:,:,None,None,None]*parts).sum(1)),arms["bank"])):
        raise ValueError("Direct mixture")
    return dict(max_writer_residual=maximum,restored=True,quiet_work=0.,
                mean_signed_gate_work=float(logs["drive"][3].mean()),
                mean_passive_writing=float(logs["drive"][2].mean()),
                mean_observation_jump=float(logs["drive"][4].mean()))


def timing(logs,meta,site):
    """Actuated-edge diagnostics. Average the two directions inside each device."""
    q = meta["q"]
    idx = np.arange(q.shape[1])
    edge = (site+1+d.N//2*(idx%2))%d.N
    def at(a):
        return a[:,idx,edge]
    def mean_side(v):
        return v.reshape(-1,3,2,*v.shape[1:]).mean(axis=2)

    gate = at(q)
    strain = at(logs["strain"])
    weight = strain*p.old.ratio(at(logs["links"]))
    share = weight/weight.sum(0)
    release = logs["release"][2][idx,edge]
    gaps = logs["snapshots"][2].reshape(len(idx),len(d.GAPS),-1)[idx,:,edge]
    qcurve = mean_side(gate.T)
    scurve = mean_side(share.T)
    traces = dict(write_fraction=mean_side((share*gate).sum(0)),
                  early_opportunity=mean_side(share[:60].sum(0)),
                  last_gate=qcurve[:,:,-1],release_strength=mean_side(release),
                  late_strength=mean_side(gaps[:,-1]))
    correct = (meta["posterior"].argmax(axis=1)==(idx//2)%3)
    traces["correct_filter"] = mean_side(correct)
    posterior = mean_side(meta["posterior"])
    return {name:dict(rows={k:v[:,j].tolist() for k,v in traces.items()},
                      means={k:float(v[:,j].mean()) for k,v in traces.items()},
                      mean_gate=qcurve[:,j].mean(0).tolist(),
                      mean_write_opportunity=scurve[:,j].mean(0).tolist(),
                      mean_filter_weights=posterior[:,j].mean(0).tolist())
            for j,name in enumerate(d.TYPES)}
