"""Design proxy using only the previous L3C test group, never the new molecules."""
from pathlib import Path
import sys

import numpy as np
from experiments.molecular_2d_aspects.study import HERE
from experiments.molecular_2d_aspects.analyze import load_text
from experiments.molecular_2d_aspects.geometry import ASPECTS, normalized
from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_matrix.prepare import digest, save


def main(out):
    raw=HERE/"raw"
    verify(raw)
    verify(HERE/"analysis")
    with np.load(raw/"molecules.npz") as f:
        d=dict(f)
    t=load_text(raw,"atlas",d)["test"]
    with np.load(HERE/"analysis/directions.npz") as fits:
        x=d["live"][d["test"]]-fits["mean"]
        proj={k:x@fits[k][:,:2] for k in ASPECTS}
    def gains(i):
        keep=np.arange(len(x))!=i
        profiles={k:normalized(z[keep]@z[keep].T) for k,z in proj.items()}
        return np.array([normalized(t[k][keep][:,keep])@(profiles[j]-profiles[h])
                         for k,j,h in (("ns","cs","cf"),("nf","cf","cs"),("cs","ns","nf"),("cf","nf","ns"))])
    se=np.std([gains(i) for i in range(len(x))],axis=0)*np.sqrt(len(x)-1)
    scale=len(x)*(se/.02)**2
    record=dict(tier="PRELIMINARY / EXPLORATORY",prior=digest(raw/"manifest.json"),
                order=["cs_to_ns","cf_to_nf","ns_to_cs","nf_to_cf"],
                gain=gains(-1).tolist(),jackknife_se=se.tolist(),
                target_se=.02,planning_rows=np.ceil(scale).astype(int).tolist(),
                aim_pairs=max(16,int(np.ceil(scale.max()/2))))
    print(record)
    save(out,record)


if __name__=="__main__":
    main(Path(sys.argv[1]))
