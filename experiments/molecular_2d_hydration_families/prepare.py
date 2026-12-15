"""Insert each I5I query into the fixed bath, using only its 2D structure."""
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_properties.prepare import OLD, verify, physical, features
from .panel import HERE, TIER, clean, digest, save, panel, flatten


def prepare(base,dest):
    stamp = clean()
    groups = panel()
    rows = flatten(groups)
    if digest(base/"input/manifest.json")!=digest(OLD/"input/manifest.json"):
        raise ValueError("Graph input seal")
    verify(base/"input")
    dest.mkdir()
    save(dest/"pre.json",dict(tier=TIER,commit=stamp,panel=digest(HERE/"panel/lock.json"),
         inputs=digest(base/"input/manifest.json"),bath=digest(base/"baths/n100000d512.npy")))
    molecules = [{k:r[k] for k in ("smiles","ik14")} for r in rows]
    data,motion = physical(base,molecules,dest)
    data["descriptors"] = np.stack([features((str(i),r["smiles"],"",r["ik14"]))[1]
                                   for i,r in enumerate(molecules)])
    np.testing.assert_allclose(data["descriptors"][:,1],[r["logp"] for r in rows],atol=1e-10,rtol=0)
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Nonfinite inputs")
    np.savez_compressed(dest/"features.npz",**data)
    save(dest/"features.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"pre.json"),
         features=digest(dest/"features.npz"),relative_edge_motion=float(motion),
         bath_peak_40=int((data["peak"]>=.40).sum())))
    print(digest(dest/"features.npz"))


if __name__=="__main__":
    prepare(*map(Path,sys.argv[1:]))
