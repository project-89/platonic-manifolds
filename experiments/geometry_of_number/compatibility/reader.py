"""No answer keys, world identifiers, masks or numerical features enter this module."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..role_blind.study import read
from ..living.study import require

UNKNOWN, REJECT, ACCEPT = -1, 0, 1


def cuts(link, landmarks):
    """Traverse only colors leaving the reference and target unchanged."""
    n = len(link)
    marks = np.full((n, len(landmarks)), UNKNOWN, dtype=np.int8)
    marks[:, 0] = 0
    conflicts = np.zeros(len(landmarks), dtype=np.int32)
    for j in range(1, len(landmarks)):
        inside = landmarks[[0, j]]
        outside = np.delete(landmarks, [0, j])
        colors = link[outside]
        k, u = np.where(colors >= 0)
        v = colors[k, u]
        graph = coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n))
        _, component = connected_components(graph, directed=False)
        yes = np.isin(component, component[inside])
        no = np.isin(component, component[outside])
        marks[yes & ~no, j] = 1
        marks[no & ~yes, j] = 0
        conflicts[j] = (yes & no).sum()
    return marks, conflicts


def profiles(marks):
    # Pack four counts in base h+1. -1 represents an incomplete pair.
    n, h = marks.shape
    complete = np.flatnonzero((marks >= 0).all(axis=1))
    known = marks[complete].astype(np.int32)
    size = known.sum(axis=1, dtype=np.int32)
    both = known @ known.T
    cells = np.stack([both, size[:, None]-both, size[None, :]-both,
                      h-size[:, None]-size[None, :]+both], axis=2)
    cells.sort(axis=2)
    packed = cells @ ((h+1)**np.arange(3, -1, -1, dtype=np.int32))
    result = np.full((n, n), UNKNOWN, dtype=np.int32)
    result[np.ix_(complete, complete)] = packed
    return result


def classify(profile, catalogue):
    decision = np.full(profile.shape, UNKNOWN, dtype=np.int8)
    if len(catalogue):
        known = profile >= 0
        decision[known] = np.isin(profile[known], catalogue)
    return decision


def predict(link):
    """Offer and gate every absent pair. Seen entries are excluded by the scorer."""
    n = len(link)
    require((n+1) & n == 0, "family size")
    h = n.bit_length()+1
    offer, votes = read(link)
    degree = (link >= 0).sum(axis=1)
    hubs = np.lexsort((np.arange(n), -degree))[:h]
    marks, conflicts = cuts(link, hubs)
    profile = profiles(marks)
    catalogue = np.unique(profile[(link >= 0) & (profile >= 0)])
    status = classify(profile, catalogue)
    fixed = np.where(profile < 0, UNKNOWN, profile < (h+1)**3).astype(np.int8)
    gated = np.where(status == REJECT, -1, offer)
    return dict(offer=offer, votes=votes, degree=degree, hubs=hubs, marks=marks,
                conflicts=conflicts, profile=profile, catalogue=catalogue,
                status=status, fixed=fixed, gated=gated)
