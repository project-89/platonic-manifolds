"""Recheck decoder changes and path averages directly, without importing the study scoring code."""
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np


def top(row, tol):
    return np.where(row >= max(row)-tol)[0].tolist()


def check(root):
    out = json.loads((root/"report.json").read_bytes())
    test = root.parent/"molecular_2d_replication_gpu/panel/panel.json"
    panel = json.loads(test.read_bytes())
    with ZipFile(root/"qwen-7.zip") as z, np.load(BytesIO(z.read("scores.npz"))) as archive:
        arms = archive["arms"].tolist()
        lengths = archive["lengths"]
        raw = archive["token_logp"]
        states = archive["scores"]
    # Slice unpadded tokens separately. Rotate the query through all three answer positions.
    by_role = {}
    for kind in ("stem","atc"):
        use = [i for i,v in enumerate(panel["triples"]) if v["kind"]==kind]
        base = arms.index("unpatched")
        rows = {}
        for name in arms:
            m = arms.index(name)
            hits, state_hits, improved, lost, ties = 0.,0.,0,0,0
            for j in use:
                for i in range(3):
                    def winner(a):
                        vals = [sum(map(float,raw[a,j,i,k,:size]))/size for k,size in enumerate(lengths[j])]
                        return top(vals, 1e-6)
                    pick, before = winner(m), winner(base)
                    match = top(states[m,j,i], 1e-10)
                    state_hits += (i in match)/len(match)
                    hits += (i in pick)/len(pick)
                    if len(pick) == len(before) == 1:
                        improved += int(i in pick and i not in before)
                        lost += int(i not in pick and i in before)
                    else:
                        ties += 1
            rows[name] = dict(state_hits=state_hits, name_hits=hits, improved=improved,lost=lost,
                              tied_transitions=ties)
        by_role[kind] = rows
        for n in out["sizes"]:
            matches = [v for key,v in rows.items() if key.startswith(f"live_{n}_")]
            actual = [v["name_hits"]/(len(use)*3) for v in matches]
            result = out["strata"][kind]
            np.testing.assert_allclose(actual,result["decoder"][str(n)]["path_scores"],atol=1e-12)
            actual = [v["state_hits"]/(len(use)*3) for v in matches]
            np.testing.assert_allclose(actual,result["state"][str(n)]["path_scores"][:len(actual)],atol=1e-12)
    return by_role


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=1, allow_nan=False))
