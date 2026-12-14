"""Post hoc 24-step sensitivity for the largest graph and width."""
import argparse
import json
from pathlib import Path
import numpy as np

from .graph import operators, verify
from .prepare import clean, digest, save
from .solver import solve, compile_ops, Ops

NAME = "n100000d2048"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    root, out = a.base,a.out
    commit = clean()
    verify(root/"graphs")
    verify(root/"baths")
    out.mkdir(exist_ok=False)
    save(out/"lock.json", dict(post_hoc=True,commit=commit,steps=24,
         archive=digest(root/"baths"/"manifest.json"),graph=digest(root/"graphs"/"manifest.json")))
    compile_ops(out/"ops.so")
    ops = Ops(out/"ops.so")
    with np.load(root/"graphs/g100000.npz") as f:
        k = operators(f["j"],f["w"],100000)[0].astype("f")
    z, diag = solve(k,2048,ops,24)
    with (out/"extended.npy").open("xb") as f:
        np.save(f,z)
    diag["sha256"] = digest(out/"extended.npy")
    old = json.loads((root/"baths"/(NAME+".json")).read_bytes())
    diag["matches_12"] = all(all(v==diag["trace"][i][key] for key,v in row.items())
                             for i,row in enumerate(old["trace"]))
    save(out/"extended.json",diag)
    print(diag["matches_12"],diag["stop"],diag["trace"][-1])


if __name__ == "__main__":
    main()
