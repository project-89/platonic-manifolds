"""Separate exploratory diagnostic. Stop at the intermediate language chart."""
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from experiments.molecular_2d_matrix.views import rotate, unit
from experiments.molecular_2d_gpu.report import credit
from .stats import interval


def bundle(root):
    panel = json.loads((root/"panel/panel.json").read_bytes())
    with ZipFile(root/"i5.zip") as z, np.load(BytesIO(z.read("inputs.npz"))) as d:
        return panel,dict(d)


def targets(root,base):
    from experiments.molecular_2d_intervention.maps import _chart
    from experiments.molecular_2d_sites.panel import inputs
    from experiments.molecular_2d_subspace.study import count_table, dictionaries, pool
    panel,d = bundle(root)
    tr = np.array(panel["train"])
    old = [r["subject"] for r in inputs()[0]]
    names = old + [r["subject"] for r in panel["rows"]]
    counts,_,vocab,p,vectors = count_table(base,names)
    result = {}
    for code,dictionary in dictionaries(vocab,p,vectors):
        if code!="atlas" and not code.startswith("gaussian"):
            continue
        table = pool(counts[-len(names):],dictionary)
        z,center,axes = _chart(table[tr])
        key = "zeronn" if code=="atlas" else code
        np.testing.assert_array_equal(z,d[key+"_x"])
        result[key] = unit((table[len(old):]-center)@axes)
    np.testing.assert_array_equal(result["zeronn"],d["name_q"])
    return result


def evaluate(root,truth):
    panel,d = bundle(root)
    def cosine(a,b):
        return a.reshape(-1,3,256)@b.reshape(-1,3,256).swapaxes(-1,-2)
    y,t = d["zeronn_x"],d["name_q"]
    tables = {"live":cosine(d["zeronn_q"],t)}
    for k in ("fixed","fp"):
        tables[k] = cosine(d[k+"_q"]@rotate(d[k+"_x"],y)[0],t)
    for i,ix in enumerate(d["shuffles"]):
        tables[f"shuffle{i}"] = cosine(d["live_q"]@rotate(d["live_x"],y[ix])[0],t)
    for i in range(8):
        k = f"gaussian{i}"
        tables[k] = cosine(d[k+"_q"],truth[k])
    scores = {k:credit(v,1e-10) for k,v in tables.items()}
    for arm,n in (("gaussian",8),("shuffle",4)):
        scores[arm] = np.mean([scores[arm+str(i)] for i in range(n)],axis=0)
    result = dict(tier="PRELIMINARY / EXPLORATORY",strata={})
    for kind in ("atc","stem"):
        ix = [i for i,t in enumerate(panel["triples"]) if t["kind"]==kind]
        boot = np.random.default_rng(891685).integers(len(ix),size=(10000,len(ix)))
        result["strata"][kind] = {
            k:dict(accuracy=interval(v[ix],boot),live_minus=interval((scores["live"]-v)[ix],boot))
            for k,v in scores.items()}
    return result,tables


if __name__=="__main__":
    root = Path(sys.argv[1])
    dest = root/"bridge"
    if len(sys.argv)>2:
        dest.mkdir()
        truth = targets(root,Path(sys.argv[2]))
        np.savez_compressed(dest/"targets.npz",**truth)
        result,tables = evaluate(root,truth)
        np.savez_compressed(dest/"scores.npz",**tables)
        (dest/"report.json").write_text(json.dumps(result,sort_keys=True,indent=1,allow_nan=False)+"\n")
    else:
        with np.load(dest/"targets.npz") as truth, np.load(dest/"scores.npz") as saved:
            result,tables = evaluate(root,truth)
            for k,v in tables.items():
                np.testing.assert_array_equal(v,saved[k])
        if json.loads((dest/"report.json").read_bytes())!=result:
            raise ValueError("Bridge summary mismatch")
    for kind,arms in result["strata"].items():
        print(kind,{k:round(arms[k]["accuracy"]["mean"],5)
                    for k in ("live","fixed","fp","shuffle","gaussian")})
