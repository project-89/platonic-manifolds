"""Post-run descriptions only, including the dispersion of the local strengths."""
from pathlib import Path
import json
import numpy as np
from .certificate import verify
from ..cell_selection.flow import require

ROOT = Path(__file__).resolve().parents[3]/"results/geometry_of_number/cell_transport/run"


def measure():
    with np.load(ROOT/"inputs.npz") as raw:
        s = raw["mirror"]
    i,j = np.where(np.triu(s,1))
    with np.load(ROOT/"mirror_local.npz") as raw:
        x,k,f = [raw[name][-1] for name in ("q","k","F")]
    c = np.sum(x[:,i]*x[:,j],axis=-1)*s[i,j]
    sim = x @ x.transpose(0,2,1)
    with np.load(ROOT/"mirror_shared.npz") as raw:
        shared = raw["F"][-1]
    require(k.shape==c.shape,"edge indexing")
    return dict(tier="PRELIMINARY / EXPLORATORY",graph=verify(),
                mirror=dict(positive_share=(c>0).mean(1).tolist(),
                            max_abs_deviation_from_line=float(np.max(abs(abs(sim)-1))),
                            median_strength_positive=float(np.median(k[c>0])),
                            median_strength_negative=float(np.median(k[c<0])),
                            local_capital=f.tolist(),shared_capital=shared.tolist(),
                            min_paired_difference=float(np.min(f-shared))))


if __name__=="__main__":
    print(json.dumps(measure(),sort_keys=True,indent=2,allow_nan=False))
