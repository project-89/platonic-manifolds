"""Build I5G inputs separately. The only bridge here is the sealed panel."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_properties.prepare import (
    OLD, verify, physical, features, count_table, dictionaries, pool)
from .panel import HERE, TIER, REFERENCES, clean, digest, save, texts, possible


def panel():
    src = HERE/"panel"
    seal = json.loads((src/"lock.json").read_bytes())
    for key in ("panel","texts"):
        if digest(src/(key+".json"))!=seal[key]:
            raise ValueError("Unsealed panel")
    if json.loads((src/"texts.json").read_bytes())!=texts():
        raise ValueError("Phrasing changed")
    p = json.loads((src/"panel.json").read_bytes())
    rows = p["rows"]
    if (len(rows)!=2*(REFERENCES+p["test_pairs"]) or p["reference_pairs"]!=REFERENCES
            or len({r["ik14"] for r in rows})!=len(rows)
            or not all(possible(a,b) for a,b in zip(rows[::2],rows[1::2]))):
        raise ValueError("Pair split")
    return p


def prepare(base,dest):
    stamp = clean()
    rows = panel()["rows"]
    if digest(base/"input/manifest.json")!=digest(OLD/"input/manifest.json"):
        raise ValueError("Molecular graph sources")
    verify(base/"input")
    dest.mkdir()
    save(dest/"pre.json",dict(tier=TIER,commit=stamp,panel=digest(HERE/"panel/lock.json"),
         inputs=digest(base/"input/manifest.json"),bath=digest(base/"baths/n100000d512.npy")))
    molecules = [{k:r[k] for k in ("smiles","ik14")} for r in rows]
    data,motion = physical(base,molecules,dest)
    data["descriptors"] = np.stack([features((str(i),r["smiles"],"",r["ik14"]))[1]
                                   for i,r in enumerate(molecules)])
    # The language inputs are ten anonymous *types*. No molecule or pairing enters pooling.
    phrases = [r["text"] for r in texts()["rows"]]
    counts,lens,vocab,freq,source = count_table(base,phrases)
    data["lengths"] = lens
    counts = counts[-len(phrases):]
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
        raise ValueError("Nonfinite inputs")
    with (dest/"features.npz").open("xb") as out:
        np.savez_compressed(out,**data)
    save(dest/"features.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"pre.json"),
         features=digest(dest/"features.npz"),relative_edge_motion=float(motion),
         bath_peak_40=int((data["peak"][2*REFERENCES:]>=.40).sum()),
         bath_scaffold=int(data["scaffold_overlap"][2*REFERENCES:].sum())))
    print("Features",digest(dest/"features.npz"))


if __name__=="__main__":
    prepare(*map(Path,sys.argv[1:]))
