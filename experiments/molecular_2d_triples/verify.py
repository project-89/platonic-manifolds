"""Recompute I4 from archived raw scores and optionally reconstruct all patches."""
import argparse
import json
from pathlib import Path
import numpy as np

from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_names.maps import SOURCES, controls
from .analysis import load_panel, summarize
from .maps import geometry, project
from .panel import ORDER, HERE, RESULTS, digest


def rebuild(raw,check_maps=False):
    p = load_panel()
    folder = RESULTS/"features"
    for f in (folder,raw):
        verify(f)
    lock = json.loads((raw/"lock.json").read_text())
    if (lock["panel"] != digest(RESULTS/"panel/panel.json") or
        lock["features"] != digest(folder/"manifest.json") or
        lock["protocol"] != digest(HERE/"PROTOCOL.md")):
        raise ValueError("Changed design")
    with np.load(raw/"controls.npz") as data:
        for k,v in controls(len(p["triples"]),3).items():
            np.testing.assert_array_equal(data[k],v)
    if check_maps:
        f = dict(np.load(folder/"features.npz"))
        rotated = dict(f,atlas=f["atlas"][::-1],gaussian0=f["gaussian0"][::-1])
        changed = dict(p,rows=p["rows"][::-1])
        for tag in ORDER:
            with np.load(raw/(tag+"_state.npz")) as d:
                states = d["states"]
                patches,mu = project(tag,p,f,states)
                for k,v in geometry(patches,mu).items():
                    np.testing.assert_array_equal(d[k],v)
            other,_ = project(tag,changed,rotated,states[::-1])
            for key in SOURCES:
                for suffix in ("","_donor","_shuffle"):
                    np.testing.assert_array_equal(patches[key+suffix],other[key+suffix])
            for key in ("native","oracle","name","spelling"):
                if np.array_equal(patches[key],other[key]):
                    raise ValueError("Privileged comparison unresponsive")
            print(tag,"maps and held-out independence OK",flush=True)
    result = summarize(raw)
    if result != json.loads((raw/"summary.json").read_text()):
        raise ValueError("Summary mismatch")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--raw",type=Path,default=RESULTS/"raw")
    cli.add_argument("--check-maps",action="store_true")
    args = cli.parse_args()
    result = rebuild(args.raw,args.check_maps)
    for task,info in result["endpoints"].items():
        print(task,info["triples"])
        for k in ("live","zeronn"):
            r = info["arms"][k]
            print(k,r["focal"]["delta"],r.get("p_holm"),r.get("screen"))
