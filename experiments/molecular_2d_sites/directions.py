"""Post hoc localization only. Does the donor contrast point towards the named state?"""
import argparse
import json
import numpy as np

from experiments.molecular_2d_intervention.measure import interval
from .analysis import panel
from .maps import project
from .panel import ORDER, RESULTS, TIER, SEED, digest, save


def differences(x):
    p = x.reshape(len(x), 2, -1).astype(float)
    d = p[:, 0] - p[:, 1]
    norm = np.linalg.norm(d, axis=1, keepdims=True)
    return np.divide(d, norm, out=np.zeros_like(d), where=norm>0)


def analyze():
    cohort = panel()
    pairs = np.asarray(cohort["stages"]["transfer"])
    folder = RESULTS/"raw/transfer"
    same = []
    raw = {}
    for i, tag in enumerate(ORDER):
        a = folder/(tag+"_mechanism_states.npz")
        b = folder/(tag+"_name_states.npz")
        if digest(a) != digest(b):
            raise ValueError("Different subject states across tasks")
        with np.load(a) as states:
            ids, values = states["ids"], states["values"]
        x = np.zeros((1011,*values.shape[1:]), dtype=values.dtype)
        x[ids] = values
        maps = project(cohort["train"], pairs, x)
        native = differences(maps["native"])
        same.append(np.diff(np.array(cohort["lengths"])[pairs,i],axis=1).ravel()==0)
        for k,v in maps.items():
            raw.setdefault(k, []).append(np.sum(differences(v)*native, axis=1))
    same = np.stack(same)
    boot = np.random.default_rng(SEED+3).integers(len(pairs), size=(10000,len(pairs)))
    rows = {}
    for arm, arrays in raw.items():
        d = np.stack(arrays)
        credit = .5 + .5*np.sign(np.where(abs(d)<1e-10,0,d))
        rows[arm] = dict(assignment=interval(credit.mean(0),boot),
                         cosine=interval(d.mean(0),boot), same_length=float(credit[same].mean()),
                         models={k:float(c.mean()) for k,c in zip(ORDER, credit)},
                         cosines=d.tolist())
    return dict(tier=TIER, status="post hoc, descriptive only", models=ORDER,
                equal_length_comparisons=int(same.sum()), pairs=pairs.tolist(), rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = analyze()
    path = RESULTS/"directions.json"
    if args.write:
        save(path,result)
    elif json.loads(path.read_text()) != json.loads(json.dumps(result)):
        raise ValueError("Changed direction readout")
    print(result["status"],result["equal_length_comparisons"])
    for k, r in result["rows"].items():
        print(k, *(round(r["assignment"][x]*100,2) for x in ("mean","low","high")),
              round(r["cosine"]["mean"],4),round(r["same_length"]*100,2))
