"""Physical features are functions only of independently inserted structures."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_matrix.prepare import features
from experiments.molecular_2d_names.features import physical
from experiments.molecular_2d_subspace.prepare import OLD
from experiments.molecular_2d_subspace.study import count_table, dictionaries, pool
from .panel import HERE, TIER, clean, digest, save


def design():
    p = HERE/"panel/panel.json"
    if digest(p)!=json.loads((p.parent/"lock.json").read_bytes())["sha256"]:
        raise ValueError("Panel seal changed")
    return json.loads(p.read_bytes())


def prepare(base, dest):
    commit = clean()
    p = design()
    rows = p["rows"]
    if digest(base/"input/manifest.json")!=digest(OLD/"input/manifest.json"):
        raise ValueError("Unpinned molecular inputs")
    verify(base/"input")
    dest.mkdir()
    save(dest/"pre.json",dict(tier=TIER,commit=commit,panel=digest(HERE/"panel/panel.json"),
              inputs=digest(base/"input/manifest.json"),bath=digest(base/"baths/n100000d512.npy")))
    # Strip everything except connectivity checks and the 2D structure before insertion.
    molecules = [{k:r[k] for k in ("smiles","ik14")} for r in rows]
    data, motion = physical(base,molecules,dest)
    data["descriptors"] = np.stack([features((str(i),r["smiles"],"",r["ik14"]))[1]
                                     for i,r in enumerate(molecules)])
    counts,lens,vocab,freq,source = count_table(base,[r["text"] for r in rows])
    np.testing.assert_array_equal(lens,[r["atlas"] for r in rows])
    counts = counts[-len(rows):]
    for key,dictionary in dictionaries(vocab,freq,source):
        if key=="counts":
            used = np.unique(counts.indices)
            data[key] = counts[:,used].toarray()
            data["vocabulary"] = vocab[used]
        elif key=="atlas" or key.startswith("gaussian"):
            data[key] = pool(counts,dictionary)
        if key=="gaussian7":
            break
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Nonfinite input")
    np.savez_compressed(dest/"features.npz",**data)
    save(dest/"features.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"pre.json"),
         features=digest(dest/"features.npz"),relative_edge_motion=float(motion),
         bath_peak_40=int((data["peak"]>=.40).sum()),bath_scaffold=int(data["scaffold_overlap"].sum())))
    print("Features", digest(dest/"features.json"))


if __name__=="__main__":
    prepare(*map(Path,sys.argv[1:]))
