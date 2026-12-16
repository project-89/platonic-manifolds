"""Exploratory comparisons specified after seeing the locked grid. No decision changes."""
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_domain.corpus import SEED
from .analyze import CROSS,TIER,compare,data,digest,extract,hit,save,verify


def paired_sources(delta):
    # The two directions concern the very same molecules.
    z = delta.mean(axis=(0,1))
    rng = np.random.default_rng(SEED+9)
    means = z[rng.integers(len(z),size=(9999,len(z)))].mean(1)
    return dict(gain=float(z.mean()),interval=np.quantile(means,[.025,.975]).tolist(),
                by_direction=delta.mean((0,2)).tolist())


def main(src,dest):
    verify(src)
    _,raw = extract(src)
    domains = ("chemistry","general","scrambled")
    wider = {d:data(raw,d,dim=2048) for d in domains}
    counts = data(raw,"counts")
    width = {d:compare(wider[d],data(raw,d,dim=256)) for d in domains}
    controls = {d:compare(wider["chemistry"],v) for d,v in (
        ("general",wider["general"]),("scrambled",wider["scrambled"]),("counts",counts))}
    cross = {d:hit(data(raw,d,panels=CROSS),10) for d in domains+("counts",)}
    source = {d:paired_sources(cross["chemistry"]-v) for d,v in cross.items() if d!="chemistry"}
    save(dest,dict(tier=TIER,post_hoc=True,multiplicity_adjusted=False,source_change=source,
          width_2048_minus_256=width,chemistry_2048_minus_controls=controls,
          raw_manifest=digest(src/"manifest.json")))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
