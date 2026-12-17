"""Descriptive paired recount. This is separate from the locked transfer decision."""
import json
from pathlib import Path
import sys

import numpy as np

from .panel import GROUPS, TIER, digest, save, verify
from .score import TOL, tag


def recount(src):
    verify(src)
    questions = json.loads((src/"lock.json").read_bytes())["groups"]
    assert questions == list(GROUPS)
    # Use the actual test group indices, never score order to select a refit.
    with np.load(src.parent/"direct"/"raw.npz") as z:
        groups = z["group"]
        assert z["test"].tolist() == json.loads((src/"setup.json").read_bytes())["test"]

    def margins(edit):
        with np.load(src/("prose_"+edit+".npz")) as z:
            return np.stack([z[tag(d,"chemistry")+"/words_role"][0] for d in ("a","b")])

    original = margins("original")
    edited = np.empty_like(original)
    for j, question in enumerate(GROUPS):
        edited[:,groups==j] = margins(question)[:,groups==j]
    a, b = (x.sum(-1) for x in (original,edited))
    assert np.isfinite([a,b]).all() and np.min(np.abs([a,b])) > TOL
    assert np.min(np.abs(original)) > TOL
    correct = (original > TOL).sum(-1)
    return dict(tier=TIER, scope="Post hoc paired recount. Rows are pair by article draw.",
                raw=digest(src/"manifest.json"), rows=a.size, draws=len(a),
                original_individual_wins=np.bincount(correct.ravel(),minlength=3).tolist(),
                original_assignment_wins_when_one_correct=int(((a>0)&(correct==1)).sum()),
                reversed_by_draw=((a>0)!=(b>0)).sum(1).tolist(),
                reversed_both_draws=int(((a>0)!=(b>0)).all(0).sum()),
                original_by_swapped_wrong_then_right=np.bincount(
                    ((a>0)*2+(b>0)).ravel(),minlength=4).reshape(2,2).tolist())


if __name__=="__main__":
    save(Path(sys.argv[2]),recount(Path(sys.argv[1])))
