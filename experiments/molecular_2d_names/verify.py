"""Recompute primary numbers and the matched controls from the raw I3 data."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.molecular_2d_matrix.graph import verify
from .analysis import load_panel, summarize, directions
from .maps import SOURCES, controls, project
from .panel import ORDER, HERE, RESULTS, digest


def rebuild(raw, check_maps=False):
    panel = load_panel()
    folder = RESULTS/"features"
    for path in (folder,raw):
        verify(path)
    lock = json.loads((raw/"lock.json").read_text())
    if (lock["panel"] != digest(RESULTS/"panel/panel.json")
            or lock["features"] != digest(folder/"manifest.json")
            or lock["protocol"] != digest(HERE/"PROTOCOL.md")):
        raise ValueError("Changed design")
    n = len(panel["pairs"])
    with np.load(raw/"controls.npz") as c:
        for key, val in controls(n).items():
            np.testing.assert_array_equal(c[key],val)
    if check_maps:
        features = dict(np.load(folder/"features.npz"))
        for tag in ORDER:
            with np.load(raw/(tag+"_state.npz")) as d:
                states = d["states"]
                patches = project(tag,panel,features,states)
                np.testing.assert_array_equal(list(patches),d["arms"])
                np.testing.assert_array_equal(directions(patches),d["cosines"])
            # Invalidate every test name and native target, leaving structures fixed.
            changed = dict(features,atlas=features["atlas"][::-1],gaussian0=features["gaussian0"][::-1])
            probe = project(tag,panel,changed,states[::-1])
            for key in SOURCES:
                for suffix in ("","_donor","_shuffle"):
                    np.testing.assert_array_equal(patches[key+suffix],probe[key+suffix])
            for key in ("native","name","oracle"):
                if np.array_equal(patches[key],probe[key]):
                    raise ValueError("Failed positive control")
            print(tag,"maps and held-out independence OK")
    result = summarize(raw)
    if result != json.loads((raw/"summary.json").read_text()):
        raise ValueError("Summary changed")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw",type=Path,default=RESULTS/"raw")
    p.add_argument("--check-maps",action="store_true")
    args = p.parse_args()
    study = rebuild(args.raw,args.check_maps)
    for endpoint, panels in study["endpoints"].items():
        for key, data in panels.items():
            print(endpoint,key,data["pairs"])
            for route in SOURCES:
                r = data["arms"][route]
                print(route, *(round(r[k]*100,2) for k in ("mean","low","high")),
                      r.get("p_holm"), r.get("screen"))
