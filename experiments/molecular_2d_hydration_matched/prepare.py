"""I5H. Insert the new structures independently and pool the two additional verbal scales."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_properties.prepare import (
    OLD, verify, physical, features, count_table, dictionaries, pool)
from .panel import HERE, TIER, clean, digest, save, original, possible, texts, prior

GROUPS = ("henry","fresh","reused")


def panel():
    d = HERE/"panel"
    seals = json.loads((d/"lock.json").read_bytes())
    if digest(d/"panel.json")!=seals["panel"] or digest(HERE/"texts.json")!=seals["texts"]:
        raise ValueError("Panel or wording changed")
    p = json.loads((d/"panel.json").read_bytes())
    if p["refs"]!=digest(prior.HERE/"panel/panel.json") or texts()!=json.loads((HERE/"texts.json").read_bytes()):
        raise ValueError("Reference or wording mismatch")
    old = original()["rows"]
    seen = {r["ik14"] for r in old}
    new = set()
    for name in GROUPS:
        rows = p["panels"][name]
        if len(rows)%2 or not all(possible(a,b) for a,b in zip(rows[::2],rows[1::2])):
            raise ValueError("Matching")
        for r in rows:
            if (r["ik14"] in seen)!=(name=="reused") or r["ik14"] in new:
                raise ValueError("Unexpected reuse")
            new.add(r["ik14"])
    if new & {r["ik14"] for r in old[:96]}:
        raise ValueError("Reference leak")
    return p["panels"]


def rows_of(groups):
    return [r for name in GROUPS for r in groups[name]]


def prepare(base,dest):
    stamp = clean()
    groups = panel()
    rows = rows_of(groups)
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
    np.savez_compressed(dest/"features.npz",**data)
    save(dest/"features.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"pre.json"),
         features=digest(dest/"features.npz"),relative_edge_motion=float(motion),
         bath_peak_40=int((data["peak"][:len(groups["henry"])]>=.40).sum())))
    print(digest(dest/"features.npz"))


if __name__=="__main__":
    prepare(*map(Path,sys.argv[1:]))
