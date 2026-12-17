"""Menu-aware benchmarks only. No reference or source input to the physical readers."""
import numpy as np
from scipy.special import logsumexp

from ..living.study import require


def exact(view, tie, base=4.):
    # likelihood under the complete rule and then deletion correction
    weights = np.stack((base**(-np.arange(6)), base**(np.arange(6)-5), np.ones(6)))
    denominator = view["counts"] @ weights.T
    outcome = view["arrival"] @ weights.T
    log_full = np.log(outcome/denominator).sum(axis=1)-np.log(32)
    q = weights[:, view["dist"]].transpose(1, 0, 2, 3)/denominator.transpose(0, 2, 1)[:, :, :, None]
    require(((q > 0) & (q < 1)).all(), "opportunity")
    logp = log_full[:, :, None] + np.log(32/31) - np.log1p(-q).sum(axis=2)
    # Equal source and deletion priors before sampling, common omitted factors.
    joint = np.exp(logp-logsumexp(logp, axis=(1, 2), keepdims=True))
    marginalized = joint.sum(axis=1)
    source_mass = joint.sum(axis=2)
    return dict(logp=logp, full=log_full, marginal=marginalized, source_mass=source_mass,
                direction=source_mass.argmax(axis=1),
                mixture=np.lexsort((tie, -marginalized), axis=1),
                near=np.lexsort((tie, -logp[:, 0]), axis=1),
                far=np.lexsort((tie, -logp[:, 1]), axis=1))


def information(benchmark):
    joint = benchmark["logp"]
    joint = np.exp(joint-logsumexp(joint, axis=(1, 2), keepdims=True))
    costs = np.arange(1, 16)
    informed = (np.sort(joint, axis=2)[:, :, ::-1] @ costs).sum(axis=1)
    hidden = np.sort(joint.sum(axis=1), axis=1)[:, ::-1] @ costs
    require((hidden >= informed-1e-10).all(), "price of hidden source")
    return dict(informed=informed, hidden=hidden, gap=hidden-informed)
