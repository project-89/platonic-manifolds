"""Post-hoc deletion diagnostics on archived 96-pair scores, without refitting."""
import argparse
import json
from pathlib import Path

import numpy as np
from .report import TIER, panel, unpack


def diagnose(root):
    _, _, controls, policies, stability = unpack(root)
    panel_data = panel()
    triples = panel_data["triples"]
    result = dict(tier=TIER, post_hoc=True)
    for group in ("stem","atc"):
        ids = np.flatnonzero([t["kind"]==group for t in triples])
        labels = np.array([triples[i]["label"] for i in ids])
        result[group] = {}
        for policy, scores in (("exchange_96",policies["exchange_96"]),("stability",stability)):
            out = {}
            for k in ("energy","state","atlas"):
                d = (scores[k].mean(0) - controls[96][k].mean(0))[ids]
                # Delete all triples from one matched group, holding all fits fixed.
                deleted = {label:float(d[labels!=label].mean()) for label in np.unique(labels)}
                out[k] = dict(estimate=float(d.mean()), low=min(deleted.values()),
                              high=max(deleted.values()), without=deleted)
            result[group][policy] = out
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    result = diagnose(args.root)
    path = args.root/"sensitivity.json"
    body = json.dumps(result,indent=1,allow_nan=False)+"\n"
    if args.write:
        with path.open("x") as f:
            f.write(body)
    elif path.read_text() != body:
        raise SystemExit("Deletion diagnostics changed")
    for group in ("stem","atc"):
        for policy, data in result[group].items():
            print(group,policy,[(k, round(100*v["low"],2),round(100*v["high"],2)) for k,v in data.items()])
